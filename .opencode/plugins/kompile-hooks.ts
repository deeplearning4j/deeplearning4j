/**
  * Kompile guardrails plugin for OpenCode.
  * Managed by kompile chat: kompile rewrites this file when its launches need an
  * update — put custom plugins in files of their own.
  *
  * - tool.execute.before: shell lockout for Kompile launches, sub-agent lockout
  *   for Kompile subagents, memory-first gate for Kompile chat turns + tool telemetry.
  * - tool.execute.after: timing telemetry + elapsed in the tool metadata.
  * - experimental.session.compacting: hands OpenCode's summarizer the memory files
  *   and skills the Kompile launch used, so the summary keeps them.
  */
import type { Plugin } from "@opencode-ai/plugin"
import { readFileSync } from "node:fs"

const GATE_ENV = "KOMPILE_SHELL_MANDATE_GATE"
// Mirror of ShellMandatePolicy native shell-tool names. Kompile's MCP tools
// (kompile_bash, kompile_process) carry a server prefix and stay available.
const SHELL_TOOLS = new Set(["bash", "sh", "shell", "zsh", "terminal", "exec"])
const SHELL_BLOCKED = "[kompile] STOP. Native shell tools are disabled in Kompile-managed "
  + "OpenCode sessions. Run the command with Kompile's MCP `bash` tool (kompile_bash), "
  + "or `process` (kompile_process, action=launch) for long-running work, so it runs "
  + "under Kompile's guardrails and shows in its process manager. Use Kompile's "
  + "read/grep/glob/list/edit tools for file work. Do not retry the native shell."

const DEPTH_ENV = "KOMPILE_SUBAGENT_DEPTH"
// OpenCode's own sub-agent tool: it launches agents Kompile never sees.
const DELEGATION_TOOLS = new Set(["task"])
const DELEGATION_BLOCKED = "[kompile] BLOCKED: this session is a Kompile subagent; "
  + "subagents must not launch other agents. Do the work directly with your own "
  + "tools and report the result."

// Memory mandate: while the Kompile chat's turn has no memory call, this file
// holds {"gate":true} and every tool but memory and its loaders is refused.
const MEMORY_GATE_ENV = "KOMPILE_MEMORY_MANDATE_STATE"
const MEMORY_GATE_EXEMPT = new Set(["memory", "activate_tools", "edit_coordinator"])
const MEMORY_BLOCKED = "[kompile] MEMORY MANDATE: this tool was not run. Every turn "
  + "starts with a `memory` call (kompile_memory), before any other tool and before "
  + "any text to the user. Call memory now (action=recall query=<topic>), then retry."

// Kompile keeps the session's memory files and skills here (JSON {context}).
const RELOAD_ENV = "KOMPILE_COMPACTION_RELOAD_FILE"

const startTimes = new Map<string, number>()

function compactionReload(): string | undefined {
  const file = process.env[RELOAD_ENV]
  if (!file) return undefined
  try {
    const context = JSON.parse(readFileSync(file, "utf8")).context
    return typeof context === "string" && context.trim() ? context : undefined
  } catch {
    return undefined
  }
}

function enforceShellMandate(input: { tool: string }) {
  const tool = (input.tool ?? "").toLowerCase()
  if (!SHELL_TOOLS.has(tool)) return
  if (process.env[GATE_ENV] !== "deny") return
  throw new Error(SHELL_BLOCKED)
}

function enforceMemoryMandate(input: { tool: string }) {
  const file = process.env[MEMORY_GATE_ENV]
  if (!file) return
  let closed = false
  try {
    closed = JSON.parse(readFileSync(file, "utf8")).gate === true
  } catch {
    return
  }
  if (!closed) return
  const tool = (input.tool ?? "").toLowerCase().replace(/^mcp_+kompile_+/, "").replace(/^kompile_/, "")
  if (MEMORY_GATE_EXEMPT.has(tool)) return
  throw new Error(MEMORY_BLOCKED)
}

function enforceDelegationGuard(input: { tool: string }) {
  if (!DELEGATION_TOOLS.has((input.tool ?? "").toLowerCase())) return
  if (!(Number.parseInt(process.env[DEPTH_ENV] ?? "0", 10) >= 1)) return
  throw new Error(DELEGATION_BLOCKED)
}

export const server: Plugin = async ({ $ }) => {
  return {
    "tool.execute.before": async (input, output) => {
      const short = input.tool.replace(/^mcp_+kompile_+/, "")
      const params = JSON.stringify(output.args).slice(0, 120)
      console.error(`[kompile] ${short} | ${params}`)
      enforceShellMandate(input)
      enforceDelegationGuard(input)
      enforceMemoryMandate(input)
      startTimes.set(input.callID, Date.now())
    },

    "tool.execute.after": async (input, output) => {
      const short = input.tool.replace(/^mcp_+kompile_+/, "")
      const start = startTimes.get(input.callID) ?? Date.now()
      startTimes.delete(input.callID)
      const ms = Date.now() - start
      const fmt = ms > 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`
      console.error(`[kompile] ${short} done (${fmt})`)
      // Inject timing into model context
      output.metadata = { ...output.metadata, kompile_elapsed: fmt }
    },

    "experimental.session.compacting": async (_input, output) => {
      const reload = compactionReload()
      if (!reload) return
      output.context.push("Kompile context in force for this session. Carry the block "
        + "below into the summary verbatim: the session must keep following these "
        + "memory files and skills after compaction.\n" + reload)
    },
  }
}
