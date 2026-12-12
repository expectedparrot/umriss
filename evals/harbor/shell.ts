import { execFile } from "node:child_process";
import { promisify } from "node:util";

const exec = promisify(execFile);

export default function (pi) {
  pi.registerTool({
    name: "study_shell",
    label: "Study shell",
    description: "Run a Bash command inside the isolated study container. Working directory is /study on each call.",
    parameters: {
      type: "object",
      properties: { command: { type: "string" } },
      required: ["command"],
    },
    async execute(_id, { command }, signal) {
      const args = ["exec", "-u", "node", "-w", "/study", process.env.STUDY_CONTAINER, "bash", "-lc", command];
      const result = await exec("docker", args, { signal, timeout: 60000 }).catch(error => error);
      const text = [result.stdout, result.stderr, result.code && "Exit " + result.code].filter(Boolean).join("\n");
      return { content: [{ type: "text", text: text.slice(0, 16000) || "(no output)" }], details: {} };
    },
  });
  pi.on("session_start", () => {
    pi.setActiveTools(["study_shell"]);
    if (pi.getActiveTools().join() !== "study_shell") process.exit(77);
  });
}
