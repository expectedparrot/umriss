"""Use Pi's local provider login while keeping task commands inside Harbor Docker."""
import asyncio
import os
import re
import subprocess
import tempfile
from pathlib import Path

from harbor.agents.base import BaseAgent


class LocalPi(BaseAgent):
    @staticmethod
    def name():
        return "local-pi"

    def version(self):
        return subprocess.check_output(["pi", "--version"], text=True).strip()

    async def setup(self, environment):
        self.container = (await environment.exec(command="hostname")).stdout.strip()
        if not re.fullmatch("[a-f0-9]{12}", self.container):
            raise RuntimeError("Expected Docker's default container hostname")

    async def run(self, instruction, environment, context, **kwargs):
        extension = Path(__file__).with_name("shell.ts").resolve()
        logs = self.logs_dir.resolve()
        with tempfile.TemporaryDirectory() as cwd, (logs / "pi.txt").open("w") as log:
            process = await asyncio.create_subprocess_exec(
                "pi", *(["--model", os.environ["EVAL_PI_MODEL"]] if os.getenv("EVAL_PI_MODEL") else []),
                "--no-extensions", "--no-skills", "--tools", "study_shell", "-e", str(extension),
                "--session-dir", str(logs / "sessions"), "--print",
                "Use study_shell for all commands and file operations.\n" + instruction,
                cwd=cwd, env={**os.environ, "STUDY_CONTAINER": self.container},
                stdout=log, stderr=asyncio.subprocess.STDOUT,
            )
            try:
                if await process.wait():
                    raise RuntimeError("Pi session failed. See agent/pi.txt.")
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
