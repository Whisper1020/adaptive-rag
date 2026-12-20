import { describe, it, expect, vi, afterEach } from "vitest";
import { cleanup, render, screen, fireEvent } from "@testing-library/react";
import { stream } from "./service";
import App from "./App";

const event = (i: number, name: string, data: object = {}) =>
  "id: " +
  i +
  "\r\nevent: " +
  name +
  "\r\ndata: " +
  JSON.stringify(data) +
  "\r\n\r\n";
function response(s: string, size = 1000) {
  const bytes = new TextEncoder().encode(s);
  return new Response(
    new ReadableStream({
      start(ctrl) {
        for (let i = 0; i < bytes.length; i += size)
          ctrl.enqueue(bytes.slice(i, i + size));
        ctrl.close();
      },
    }),
  );
}
describe("SSE 字节流", () => {
  it.each([1, 7, 4096])("跨包及连续事件 %i", async (size) => {
    const cb = vi.fn();
    const token = event(1, "token", { text: "中文" });
    const result = await stream(
      response(
        ": ping\r\n\r\n" +
          token +
          token +
          event(2, "answer", { answer: "最终回答" }) +
          event(3, "done"),
        size,
      ),
      cb,
    );
    expect(cb).toHaveBeenCalledExactlyOnceWith("token", { text: "中文" });
    expect(result.answer).toBe("最终回答");
  });
  it.each([
    [event(1, "error", { message: "失败" }), "失败"],
    [event(1, "answer", { answer: "未完成" }), "中断"],
    [event(1, "done"), "缺少"],
  ])("非正常结束 %s", async (s, why) => {
    await expect(stream(response(s), vi.fn())).rejects.toThrow(why);
  });
  it("主动停止", async () => {
    const r = new Response(
      new ReadableStream({
        start(ctrl) {
          ctrl.error(new DOMException("中止", "AbortError"));
        },
      }),
    );
    await expect(stream(r, vi.fn())).rejects.toMatchObject({
      name: "AbortError",
    });
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function login() {
  render(<App />);
  fireEvent.change(screen.getByLabelText("演示凭证"), {
    target: { value: crypto.randomUUID() },
  });
  fireEvent.click(screen.getByText("进入工作台"));
}
it("认证失败可重试", async () => {
  vi.stubGlobal("fetch", async () =>
    Response.json({ message: "凭证无效" }, { status: 401 }),
  );
  login();
  expect((await screen.findByRole("alert")).textContent).toBe("凭证无效");
});
it.each(["executed", "replayed", "expired", "failed"])(
  "从服务端恢复会话与确认卡片 %s",
  async (status) => {
    let clicked = false;
    vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
      if (url.endsWith("/ready")) return Response.json({ llm: "disabled" });
      if (url.includes("offset="))
        return Response.json({
          items: [{ session_id: "s", title: "我的会话" }],
        });
      if (url.endsWith("/confirm")) {
        expect(JSON.parse(init.body as string)).toEqual({
          session_id: "s",
          confirm: true,
        });
        clicked = true;
        if (status === "failed")
          return Response.json({ message: "操作失败" }, { status: 409 });
        return Response.json({ replayed: status === "replayed" });
      }
      const action = {
        status:
          status === "expired"
            ? "expired"
            : clicked && status !== "failed"
              ? "executed"
              : "pending",
        action_id: "a",
        arguments: {},
        summary: "模拟取消",
        expires_at: Date.now() / 1000 + 300,
      };
      return Response.json({
        messages: [
          {
            message_id: 1,
            role: "assistant",
            content: "历史回答",
          },
          {
            message_id: 2,
            role: "assistant",
            content: "等待确认，尚未执行。",
            pending_action: action,
          },
        ],
        pending_actions: [],
      });
    });
    login();
    expect(await screen.findByText("历史回答")).toBeTruthy();
    expect(screen.queryByText("等待确认，尚未执行。")).toBeNull();
    if (status === "expired") {
      expect(screen.getByText("已过期")).toBeTruthy();
      expect(screen.queryByText("确认操作")).toBeNull();
    } else {
      fireEvent.click(screen.getByText("确认操作"));
      if (status === "failed")
        expect(await screen.findByText("操作失败")).toBeTruthy();
      else expect(await screen.findByText("已执行")).toBeTruthy();
      if (status === "replayed")
        expect(screen.getByText(/此前已执行/)).toBeTruthy();
    }
  },
);
