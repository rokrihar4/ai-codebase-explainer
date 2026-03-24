#!/usr/bin/env python3
"""AI Codebase Explainer - Understand any GitHub repo with Claude or Qwen via Ollama."""

import os
import sys
import tempfile
import subprocess
import argparse
from pathlib import Path

SKIP_DIRS = {
    '.git', 'node_modules', '__pycache__', '.venv', 'venv',
    'dist', 'build', '.next', '.nuxt', 'coverage', '.pytest_cache',
    '.mypy_cache', '.tox', 'eggs', '.eggs',
}
SKIP_EXTENSIONS = {
    '.pyc', '.pyo', '.class', '.o', '.so', '.dll', '.exe',
    '.jpg', '.jpeg', '.png', '.gif', '.ico', '.svg', '.pdf',
    '.zip', '.tar', '.gz', '.whl', '.min.js', '.min.css',
    '.map', '.lock',
}
MAX_FILE_SIZE = 50 * 1024   # 50 KB per file
MAX_TOTAL_CHARS = 150_000   # total context budget

PRIORITY_GLOBS = [
    'README*', 'CLAUDE.md', 'AGENTS.md',
    'package.json', 'pyproject.toml', 'setup.py', 'setup.cfg',
    'requirements*.txt', 'Cargo.toml', 'go.mod',
    'Dockerfile', 'docker-compose*', '.env.example',
    'main.*', 'app.*', 'index.*', 'server.*', 'api.*',
]

BACKENDS = {
    'claude':      {'models': ['claude-sonnet-4-6', 'claude-opus-4-6', 'claude-haiku-4-5-20251001']},
    'ollama':      {'models': ['qwen3', 'qwen2.5-coder', 'llama3', 'mistral']},
}


# ---------------------------------------------------------------------------
# Repo helpers
# ---------------------------------------------------------------------------

def clone_repo(url: str, target: str) -> bool:
    print(f"Cloning {url} ...")
    result = subprocess.run(
        ['git', 'clone', '--depth=1', url, target],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"Clone failed:\n{result.stderr.strip()}")
        return False
    return True


def file_tree(root: Path) -> str:
    lines = []
    for path in sorted(root.rglob('*')):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            rel = path.relative_to(root)
            indent = '  ' * (len(rel.parts) - 1)
            lines.append(f"{indent}{path.name}")
    return '\n'.join(lines[:600])


def read_files(root: Path) -> dict[str, str]:
    seen: set[Path] = set()
    ordered: list[Path] = []

    for pattern in PRIORITY_GLOBS:
        for p in sorted(root.glob(pattern)) + sorted(root.rglob(pattern)):
            if p.is_file() and p not in seen:
                seen.add(p)
                ordered.append(p)

    for p in sorted(root.rglob('*')):
        if p.is_file() and p not in seen:
            seen.add(p)
            ordered.append(p)

    files: dict[str, str] = {}
    total = 0

    for path in ordered:
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in SKIP_EXTENSIONS:
            continue
        if path.stat().st_size > MAX_FILE_SIZE:
            continue
        try:
            content = path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue

        key = str(path.relative_to(root))
        if total + len(content) > MAX_TOTAL_CHARS:
            files[key] = content[:800] + '\n... [truncated due to context limit]'
            break

        files[key] = content
        total += len(content)

    return files


def build_context(tree: str, files: dict[str, str]) -> str:
    parts = [f"## Repository File Tree\n```\n{tree}\n```"]
    for name, content in files.items():
        parts.append(f"## {name}\n```\n{content}\n```")
    return '\n\n'.join(parts)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

class ClaudeBackend:
    def __init__(self, model: str) -> None:
        from anthropic import Anthropic
        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            print('Error: ANTHROPIC_API_KEY is not set.')
            sys.exit(1)
        self.client = Anthropic(api_key=api_key)
        self.model = model

    def chat(self, system: str, history: list[dict]) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=6000,
            system=system,
            messages=history,
        )
        return resp.content[0].text


class OllamaBackend:
    def __init__(self, model: str, host: str = 'http://localhost:11434') -> None:
        from openai import OpenAI
        self.client = OpenAI(base_url=f'{host}/v1', api_key='ollama')
        self.model = model

    def chat(self, system: str, history: list[dict]) -> str:
        messages = [{'role': 'system', 'content': system}] + history
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=6000,
            messages=messages,
        )
        return resp.choices[0].message.content


def make_backend(backend: str, model: str, ollama_host: str):
    if backend == 'claude':
        return ClaudeBackend(model)
    elif backend == 'ollama':
        return OllamaBackend(model, host=ollama_host)
    else:
        print(f"Unknown backend: {backend}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

INIT_QUESTION = (
    "Give me:\n"
    "1. A short paragraph describing what this project does.\n"
    "2. The key files and their roles (bullet list).\n"
    "3. A concise description of the overall architecture and data flow."
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='AI Codebase Explainer — ask anything about a GitHub repo.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Examples:\n'
            '  python explainer.py https://github.com/user/repo\n'
            '  python explainer.py https://github.com/user/repo --backend ollama\n'
            '  python explainer.py https://github.com/user/repo --backend ollama --model qwen3.5:9b\n'
            '  python explainer.py https://github.com/user/repo --backend claude --model claude-opus-4-6\n'
        ),
    )
    parser.add_argument('repo', nargs='?', help='GitHub repository URL')
    parser.add_argument(
        '--backend', choices=['claude', 'ollama'], default='claude',
        help='LLM backend to use (default: claude)',
    )
    parser.add_argument(
        '--model', default=None,
        help='Model name override (default: claude-sonnet-4-6 or qwen3)',
    )
    parser.add_argument(
        '--ollama-host', default='http://localhost:11434',
        help='Ollama base URL (default: http://localhost:11434)',
    )
    args = parser.parse_args()

    # Default models per backend
    if args.model is None:
        args.model = 'claude-sonnet-4-6' if args.backend == 'claude' else 'qwen3'

    repo_url = args.repo or input('GitHub repo URL: ').strip()
    if not repo_url:
        print('No URL provided.')
        sys.exit(1)

    print(f"Backend: {args.backend}  |  Model: {args.model}\n")
    llm = make_backend(args.backend, args.model, args.ollama_host)

    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = Path(tmpdir) / 'repo'
        if not clone_repo(repo_url, str(repo_dir)):
            sys.exit(1)

        print('Reading files ...')
        tree = file_tree(repo_dir)
        files = read_files(repo_dir)
        context = build_context(tree, files)
        print(f'Loaded {len(files)} file(s).\n')

        system = (
            "You are an expert software architect and code reviewer.\n"
            "The user has provided a GitHub repository for you to analyze.\n"
            "Here is the full codebase context:\n\n"
            f"{context}\n\n"
            "Answer every question accurately. "
            "Reference specific files and line ranges when relevant. "
            "Be concise unless asked for detail."
        )

        print('Generating summary ...\n')
        summary = llm.chat(system, [{'role': 'user', 'content': INIT_QUESTION}])
        print(summary)

        history = [
            {'role': 'user',      'content': INIT_QUESTION},
            {'role': 'assistant', 'content': summary},
        ]

        print('\n' + '─' * 60)
        print('Ask anything about the codebase. Type "quit" to exit.')
        print('─' * 60 + '\n')

        while True:
            try:
                question = input('You: ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nGoodbye!')
                break

            if not question:
                continue
            if question.lower() in ('quit', 'exit', 'q'):
                print('Goodbye!')
                break

            history.append({'role': 'user', 'content': question})
            answer = llm.chat(system, history)
            history.append({'role': 'assistant', 'content': answer})
            print(f'\nAssistant: {answer}\n')


if __name__ == '__main__':
    main()
