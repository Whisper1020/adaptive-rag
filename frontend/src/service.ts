export type Action = {
  action_id: string;
  summary: string;
  status: string;
  expires_at: number;
  arguments: { order_id: string; reason?: string };
  tool_name: string;
};
export type Answer = {
  answer: string;
  strategy: string;
  source: string;
  refused: boolean;
  pending_action?: Action;
  citations?: {
    chunk_id: string;
    title: string;
    section: string;
    content: string;
  }[];
  tools?: { name: string; status: string }[];
  latency?: { service_ms: number };
  trace_id: string;
};
export type Session = { title: string; session_id: string; updated_at: number };
export type Row = Partial<Answer> & {
  role: string;
  content: string;
  message_id?: number;
};
export type History = Session & {
  messages: Row[];
  more: boolean;
  pending_actions: Action[];
};
export type Progress = { name?: string; session_id?: string; text?: string };

export async function request(
  token: string,
  path: string,
  body?: object,
  signal?: AbortSignal,
) {
  const r = await fetch("/api/v1" + path, {
    method: body ? "POST" : "GET",
    headers: {
      Authorization: "Bearer " + token,
      "Content-Type": "application/json",
    },
    body: body && JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    const detail = await r.json().catch(() => null);
    throw Error(detail?.message || "服务暂时不可用");
  }
  return r;
}

export async function stream(
  response: Response,
  notify: (event: string, data: Progress) => void,
): Promise<Answer> {
  if (!response.body) throw Error("没有收到有效的数据流");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const seen = new Set<string>();
  let buffer = "",
    answer: Answer | undefined;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop()!;
      for (const part of parts) {
        const lines = part.split(/\r?\n/);
        const field = (key: string) =>
          lines
            .filter((l) => l.startsWith(key + ":"))
            .map((l) => l.slice(key.length + 1).trimStart())
            .join("\n");
        const id = field("id"),
          event = field("event");
        if (!event || (id && seen.has(id))) continue;
        if (id) seen.add(id);
        const data = JSON.parse(field("data") || "{}");
        if (event === "error") throw Error(data.message || "回答失败");
        if (event === "done") {
          if (!answer) throw Error("缺少完整回答");
          return answer;
        }
        if (event === "answer") answer = data;
        else if (!answer) notify(event, data);
      }
      if (done) throw Error("连接中断，请重新打开会话核对结果");
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
