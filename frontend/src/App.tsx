import { useState, useRef, useEffect } from "react";
import Markdown from "react-markdown";
import {
  ArrowUp,
  Check,
  ChevronDown,
  Clock3,
  LogOut,
  MessageSquare,
  Plus,
  BookOpen,
  Package,
  ShieldCheck,
  Square,
  Menu,
  X,
  RefreshCw,
  Headphones,
  Truck,
  ShoppingBag,
} from "lucide-react";
import { request, stream } from "./service";
import type { Action, Row, Session, History } from "./service";

const labels: Record<string, string> = {
  guardrail: "检查问题",
  classify: "识别意图",
  route: "选择处理方式",
  single: "检索政策",
  multi: "核对政策",
  agent: "调用业务工具",
  verify: "核验回答",
  generate: "生成回答",
  correct: "修正回答",
  direct: "准备回答",
  refuse: "核对服务范围",
};
const states: Record<string, string> = {
  rejected: "已拒绝",
  invalidated: "订单状态已变更",
  executed: "已执行",
  expired: "已过期",
  pending: "等待确认",
};
const prompts = [
  [BookOpen, "售后政策", "定制马克杯支持七天无理由退货吗？"],
  [Truck, "物流进度", "查询订单 ORD10001 的物流进度"],
  [Package, "订单状态", "查询订单 ORD10003"],
] as const;
type Decide = (id: string, accept: boolean) => void;

function Card({
  action,
  busy,
  decide,
}: {
  action: Action;
  busy: boolean;
  decide: Decide;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (action.status !== "pending") return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [action.status]);
  const status =
    action.status === "pending" && now >= action.expires_at * 1000
      ? "expired"
      : action.status;
  return (
    <div className="card">
      <strong>
        <ShieldCheck size={18} /> {states[status] || status}
      </strong>
      <div>{action.summary.split("，")[0]}</div>
      {action.arguments.reason && <div>原因 · {action.arguments.reason}</div>}
      {status === "pending" && (
        <>
          <small>
            有效至 {new Date(action.expires_at * 1000).toLocaleTimeString()} ·
            仅操作模拟订单
          </small>
          <div className="buttons">
            <button
              className="primary"
              disabled={busy}
              onClick={() => decide(action.action_id, true)}
            >
              确认操作
            </button>
            <button
              disabled={busy}
              onClick={() => decide(action.action_id, false)}
            >
              拒绝
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function Message({
  row,
  busy,
  decide,
}: {
  row: Row;
  busy: boolean;
  decide: Decide;
}) {
  if (row.role === "user") return <div className="question">{row.content}</div>;
  if (row.role === "receipt")
    return (
      <div className="receipt">
        <Check size={16} />
        {row.content}
      </div>
    );
  return (
    <article>
      <div className="avatar">
        <Headphones size={19} />
      </div>
      <div className="reply">
        <strong>拾光客服</strong>
        {row.refused && <small> · 暂无法回答</small>}
        <Markdown
          allowedElements={[
            "p",
            "strong",
            "em",
            "ul",
            "ol",
            "li",
            "blockquote",
            "code",
            "pre",
            "h2",
            "h3",
            "br",
          ]}
          unwrapDisallowed
        >
          {row.pending_action
            ? "已生成以下操作提案。请以卡片状态和服务端回执为准。"
            : row.content}
        </Markdown>
        {row.pending_action && (
          <Card action={row.pending_action} busy={busy} decide={decide} />
        )}
        {row.citations?.map((c, i) => (
          <details className="ref" key={c.chunk_id}>
            <summary>
              <BookOpen size={14} />
              {i + 1} · {c.title} / {c.section}
              <ChevronDown size={14} />
            </summary>
            {c.content}
            <small>{c.chunk_id}</small>
          </details>
        ))}
        {row.strategy && (
          <details className="trace">
            <summary>
              <Clock3 size={13} /> 执行详情 · {row.strategy.toUpperCase()} ·{" "}
              {Math.round(row.latency?.service_ms || 0)} ms{" "}
              <ChevronDown size={13} />
            </summary>
            {row.tools?.map((t, i) => (
              <div key={i}>
                {t.name} · {t.status}
              </div>
            ))}
            <div>追踪编号 {row.trace_id}</div>
          </details>
        )}
      </div>
    </article>
  );
}

function Brand() {
  return (
    <div className="brand">
      <span>
        <ShoppingBag size={21} />
      </span>
      拾光商城
    </div>
  );
}

export default function App() {
  const [key, setKey] = useState(""),
    [token, setToken] = useState("");
  const [list, setList] = useState<Session[]>([]),
    [more, setMore] = useState(false);
  const [sid, setSid] = useState(""),
    [rows, setRows] = useState<Row[]>([]),
    [older, setOlder] = useState(false),
    [orphans, setOrphans] = useState<Action[]>([]);
  const [busy, setBusy] = useState(false),
    [stage, setStage] = useState(""),
    [partial, setPartial] = useState("");
  const [error, setError] = useState(""),
    [notice, setNotice] = useState(""),
    [input, setInput] = useState(""),
    [menu, setMenu] = useState(false);
  const abort = useRef<AbortController | null>(null),
    end = useRef<HTMLDivElement>(null);
  const [offline, setOffline] = useState(true);
  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "nearest" });
  }, [sid, stage, partial, rows.at(-1)?.content]);

  async function work(fn: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await fn();
    } catch (e) {
      setError(
        e instanceof TypeError
          ? "服务暂时不可用，请检查连接"
          : e instanceof Error
            ? e.message
            : "操作失败",
      );
    } finally {
      setBusy(false);
      setStage("");
      setPartial("");
      abort.current = null;
    }
  }
  async function refresh(auth = token, append = false) {
    const page = await (
      await request(auth, "/sessions?offset=" + (append ? list.length : 0))
    ).json();
    setList(append ? [...list, ...page.items] : page.items);
    setMore(page.more);
    return page.items as Session[];
  }
  async function load(id: string, auth = token, before?: number) {
    const data: History = await (
      await request(
        auth,
        "/sessions/" + id + (before ? "?before=" + before : ""),
      )
    ).json();
    const all = before ? [...data.messages, ...rows] : data.messages;
    if (!before && id !== sid) setInput("");
    setRows(all);
    setSid(id);
    setOlder(data.more);
    setMenu(false);
    setOrphans(
      data.pending_actions.filter(
        (a) => !all.some((r) => r.pending_action?.action_id === a.action_id),
      ),
    );
  }
  async function login() {
    const auth = key.trim();
    const info = await (await request(auth, "/ready")).json();
    const first = await refresh(auth);
    if (first.length) await load(first[0].session_id, auth);
    setToken(auth);
    setKey("");
    setOffline(info.llm === "disabled");
  }
  async function create() {
    const s = await (await request(token, "/sessions", {})).json();
    setInput("");
    await load(s.session_id);
    await refresh();
  }
  function decide(id: string, confirm: boolean) {
    void work(async () => {
      try {
        const r = await (
          await request(token, "/actions/" + id + "/confirm", {
            session_id: sid,
            confirm,
          })
        ).json();
        setNotice(
          r.replayed
            ? "此前已执行，已恢复原回执"
            : r.status === "rejected"
              ? "已拒绝操作"
              : "操作完成，回执已保存",
        );
      } finally {
        await load(sid);
        await refresh();
      }
    });
  }
  function send(raw: string) {
    const message = raw.trim();
    if (!message || busy) return;
    void work(async () => {
      let current = sid;
      const controller = new AbortController();
      abort.current = controller;
      setInput("");
      setStage("连接客服");
      setRows([...rows, { role: "user", content: message }]);
      try {
        const r = await request(
          token,
          "/chat/stream",
          { message, session_id: sid || undefined },
          controller.signal,
        );
        const ans = await stream(r, (event, d) => {
          if (event === "started" && d.session_id) {
            current = d.session_id;
            setSid(current);
          }
          if (event === "node") setStage(labels[d.name!] || "处理中");
          if (event === "token") {
            setStage("展示回答");
            setPartial((v) => v + d.text);
          }
        });
        setPartial("");
        setStage("");
        setRows((rs) => [
          ...rs,
          { ...ans, role: "assistant", content: ans.answer },
        ]);
      } catch (e) {
        if (controller.signal.aborted)
          setNotice("已停止接收，刷新可核对已保存的结果");
        else throw e;
      } finally {
        abort.current = null;
        if (current) await load(current);
        else setRows([]);
        await refresh();
      }
    });
  }
  if (!token)
    return (
      <main className="login">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void work(login);
          }}
        >
          <Brand />
          <h1>登录客服中心</h1>
          <p>输入服务端分配的演示凭证，继续你的会话。</p>
          <label>
            演示凭证
            <input
              type="password"
              autoComplete="off"
              value={key}
              onChange={(e) => setKey(e.target.value)}
              placeholder="输入演示 Token"
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <button disabled={!key.trim() || busy} className="primary">
            {busy ? "正在连接…" : "进入工作台"}
          </button>
        </form>
      </main>
    );
  return (
    <div className="shell">
      <aside className={menu ? "open" : ""}>
        <div className="top">
          <Brand />
          <button className="mobile" onClick={() => setMenu(false)}>
            <X />
          </button>
        </div>
        <button
          className="primary new"
          disabled={busy}
          onClick={() => work(create)}
        >
          <Plus size={18} /> 新建会话
        </button>
        <div className="caption">历史会话</div>
        <nav>
          {list.map((s) => (
            <button
              disabled={busy}
              key={s.session_id}
              className={s.session_id === sid ? "selected" : ""}
              onClick={() => work(() => load(s.session_id))}
            >
              <MessageSquare size={16} />
              <span>{s.title}</span>
            </button>
          ))}
          {more && (
            <button
              disabled={busy}
              onClick={() =>
                work(async () => {
                  await refresh(token, true);
                })
              }
            >
              更多会话
            </button>
          )}
        </nav>
        <div className="account">
          <div className="user">演</div>
          <div>
            演示用户<small>模拟商城环境</small>
          </div>
          <button
            disabled={busy}
            aria-label="退出"
            onClick={() => location.reload()}
          >
            <LogOut size={17} />
          </button>
        </div>
      </aside>
      <main>
        <header>
          <button
            className="mobile"
            aria-label="历史会话"
            onClick={() => setMenu(true)}
          >
            <Menu />
          </button>
          <strong>客服中心</strong>
          <span className="badge">{offline ? "离线检索" : "智能问答"}</span>
          <button
            disabled={busy}
            title="刷新会话"
            onClick={() =>
              work(async () => {
                if (sid) await load(sid);
                await refresh();
              })
            }
          >
            <RefreshCw size={16} />
          </button>
        </header>
        <div className="scroll">
          <section>
            {older && (
              <button
                className="older"
                disabled={busy}
                onClick={() => work(() => load(sid, token, rows[0].message_id))}
              >
                查看更早消息
              </button>
            )}
            {!rows.length && !orphans.length && (
              <div className="welcome">
                <div className="hero">
                  <Headphones size={36} />
                </div>
                <h1>你好，有什么可以帮你？</h1>
                <p>查询订单、跟踪物流，或了解商城售后政策。</p>
                <div className="prompts">
                  {prompts.map(([Icon, title, q]) => (
                    <button disabled={busy} key={title} onClick={() => send(q)}>
                      <Icon size={21} />
                      <strong>{title}</strong>
                      <small>{q}</small>
                    </button>
                  ))}
                </div>
              </div>
            )}
            {rows.map((row, i) => (
              <Message
                row={row}
                key={row.message_id ?? "local" + i}
                busy={busy}
                decide={decide}
              />
            ))}
            {orphans.map((a) => (
              <Card key={a.action_id} action={a} busy={busy} decide={decide} />
            ))}
            {stage && (
              <div role="status" className="progress">
                {stage}… {partial}
              </div>
            )}
            <div ref={end} />
          </section>
        </div>
        <footer>
          {(error || notice) && (
            <div role={error ? "alert" : "status"}>{error || notice}</div>
          )}
          <div className="composer">
            <textarea
              disabled={busy}
              rows={2}
              aria-label="消息"
              value={input}
              placeholder="输入问题，例如订单号或退货条件…"
              maxLength={2000}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  send(input);
                }
              }}
            />
            <div className="bottom">
              <small>Enter 发送 · Shift + Enter 换行</small>
              {stage ? (
                <button
                  className="primary"
                  aria-label="停止"
                  onClick={() => abort.current?.abort()}
                >
                  <Square size={16} />
                </button>
              ) : (
                <button
                  aria-label="发送"
                  disabled={!input.trim() || busy}
                  className="primary"
                  onClick={() => send(input)}
                >
                  <ArrowUp size={19} />
                </button>
              )}
            </div>
          </div>
          <small>
            {busy && !stage
              ? "正在同步会话…"
              : "仅供演示 · 业务操作需要单独确认"}
          </small>
        </footer>
      </main>
    </div>
  );
}
