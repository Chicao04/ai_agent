#!/usr/bin/env python3
"""
main.py - Điểm khởi động của AI Agent Project

Cung cấp 3 chế độ chạy:
1. CLI (run)   - Chạy agent với một query đơn
2. Chat        - Interactive chat trong terminal
3. API         - Khởi động REST API server
4. Tools       - Xem danh sách tools có sẵn

Usage:
    python main.py run --query "Thời tiết Hà Nội?"
    python main.py chat
    python main.py api
    python main.py tools
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Đảm bảo root directory trong Python path
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import print as rprint

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

# ── CLI App ────────────────────────────────────────────────

app = typer.Typer(
    name="ai-agent",
    help="🤖 AI Agent - Trợ lý thông minh với khả năng sử dụng công cụ",
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()
logger = get_logger(__name__)

VERSION = "1.0.0"
BANNER = """
[bold green]
 █████╗ ██╗      █████╗  ██████╗ ███████╗███╗   ██╗████████╗
██╔══██╗██║     ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝
███████║██║     ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║   
██╔══██║██║     ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║   
██║  ██║███████╗██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║   
╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝   
[/bold green]
[dim]AI Agent with ReAct Framework • v{version}[/dim]
"""


def print_banner() -> None:
    """In banner khi khởi động."""
    console.print(BANNER.format(version=VERSION))


def _setup() -> None:
    """Khởi tạo config và logging."""
    config = get_config()
    setup_logging(
        level=config.log_level,
        log_format=config.log_format,
        log_file=config.log_file,
    )
    return config


# ── Commands ───────────────────────────────────────────────

@app.command(name="run", help="Chạy agent với một câu hỏi đơn lẻ")
def cmd_run(
    query: str = typer.Option(
        ..., "--query", "-q", help="Câu hỏi hoặc nhiệm vụ cho agent"
    ),
    session_id: str | None = typer.Option(
        None, "--session", "-s", help="Session ID (tùy chọn)"
    ),
    max_iter: int = typer.Option(
        15, "--max-iter", "-m", help="Số vòng lặp tối đa"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Hiển thị chi tiết quá trình"
    ),
) -> None:
    """🚀 Chạy agent với một query duy nhất."""
    config = _setup()

    if verbose:
        config.agent_verbose = True

    from src.agent import Agent
    from rich.markdown import Markdown
    from src.utils.helpers import format_duration

    print_banner()

    async def _run() -> None:
        agent = Agent(config=config)

        with console.status(f"[bold green]🤔 Đang xử lý: {query[:60]}...[/bold green]"):
            result = await agent.run(
                query=query,
                session_id=session_id,
                max_iterations=max_iter,
            )

        # Print result
        status_color = "green" if result.is_success() else "red"
        status_icon = "✅" if result.is_success() else "❌"

        console.print(
            Panel(
                Markdown(result.answer),
                title=f"[{status_color}]{status_icon} Kết quả[/{status_color}]",
                border_style=status_color,
            )
        )

        # Stats
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(style="dim")
        table.add_column(style="bold")
        table.add_row("⏱️  Thời gian", format_duration(result.execution_time))
        table.add_row("🔄 Vòng lặp", str(result.iterations))
        table.add_row("🔧 Tools dùng", ", ".join(result.tools_used) or "không có")
        table.add_row("🎫 Tokens", str(result.total_tokens))
        table.add_row("📋 Session", result.session_id)

        console.print("\n")
        console.print(Panel(table, title="[dim]📊 Thống kê[/dim]", border_style="dim"))

    asyncio.run(_run())


@app.command(name="chat", help="Chạy interactive chat với agent")
def cmd_chat(
    session_id: str | None = typer.Option(
        None, "--session", "-s", help="Tiếp tục session cũ"
    ),
) -> None:
    """💬 Chat tương tác với AI Agent trong terminal."""
    config = _setup()

    from src.agent import Agent

    print_banner()

    async def _chat() -> None:
        agent = Agent(config=config)
        await agent.chat(session_id=session_id)

    asyncio.run(_chat())


@app.command(name="api", help="Khởi động REST API server")
def cmd_api(
    host: str = typer.Option(None, "--host", help="Host (mặc định từ .env)"),
    port: int = typer.Option(None, "--port", "-p", help="Port (mặc định từ .env)"),
    reload: bool = typer.Option(None, "--reload/--no-reload", help="Auto-reload khi code thay đổi"),
) -> None:
    """🌐 Khởi động FastAPI REST API server."""
    config = _setup()

    _host = host or config.api_host
    _port = port or config.api_port
    _reload = reload if reload is not None else config.api_reload

    print_banner()

    console.print(
        Panel(
            f"[bold]🌐 API Server đang khởi động...[/bold]\n\n"
            f"  Host:    [cyan]{_host}[/cyan]\n"
            f"  Port:    [cyan]{_port}[/cyan]\n"
            f"  Docs:    [link=http://{_host}:{_port}/docs]http://{_host}:{_port}/docs[/link]\n"
            f"  Health:  [link=http://{_host}:{_port}/api/v1/health]http://{_host}:{_port}/api/v1/health[/link]\n"
            f"  Reload:  [cyan]{_reload}[/cyan]",
            title="[bold green]🚀 Starting API Server[/bold green]",
            border_style="green",
        )
    )

    try:
        import uvicorn
        from src.api.routes import create_app

        uvicorn.run(
            "src.api.routes:create_app",
            host=_host,
            port=_port,
            reload=_reload,
            log_level=config.api_log_level,
            factory=True,
        )
    except ImportError:
        console.print("[red]❌ Cần cài uvicorn: pip install uvicorn[standard][/red]")
        raise typer.Exit(1)


@app.command(name="tools", help="Xem danh sách tools có sẵn")
def cmd_tools() -> None:
    """🛠️ Hiển thị danh sách và thông tin các tools."""
    config = _setup()
    from src.tools import get_default_tools

    tools = get_default_tools(config)

    print_banner()

    table = Table(
        title="🛠️  Danh sách Tools",
        show_header=True,
        header_style="bold magenta",
        border_style="blue",
    )
    table.add_column("Tên Tool", style="bold cyan", width=20)
    table.add_column("Mô tả", width=50)
    table.add_column("Params", style="dim", width=20)
    table.add_column("API Key?", justify="center", width=10)

    api_required = {
        "search": bool(config.serper_api_key),
        "weather": bool(config.openweather_api_key),
        "calculator": None,
        "file_manager": None,
    }

    for tool in tools:
        params = ", ".join(tool.parameters.keys())
        api_status = api_required.get(tool.name)

        if api_status is None:
            api_cell = "[dim]Không cần[/dim]"
        elif api_status:
            api_cell = "[green]✅ Có[/green]"
        else:
            api_cell = "[yellow]⚠️ Chưa có[/yellow]"

        table.add_row(tool.name, tool.description[:70], params, api_cell)

    console.print(table)
    console.print(
        f"\n[dim]Thêm API keys vào file [bold].env[/bold] để kích hoạt đầy đủ tính năng[/dim]"
    )


@app.command(name="demo", help="Chạy demo với các ví dụ có sẵn")
def cmd_demo() -> None:
    """🎯 Chạy demo agent với các ví dụ từ data/examples.json."""
    config = _setup()

    import json
    from src.agent import Agent
    from src.utils.helpers import format_duration
    from rich.markdown import Markdown

    examples_file = Path("data/examples.json")
    if not examples_file.exists():
        console.print("[red]Không tìm thấy data/examples.json[/red]")
        raise typer.Exit(1)

    examples = json.loads(examples_file.read_text(encoding="utf-8"))

    print_banner()

    async def _demo() -> None:
        agent = Agent(config=config)

        console.print(f"[bold]🎯 Chạy {len(examples)} ví dụ demo...[/bold]\n")

        for i, example in enumerate(examples[:3], 1):  # Chỉ chạy 3 ví dụ đầu
            console.print(
                Panel(
                    f"[bold]{example['query']}[/bold]\n"
                    f"[dim]Category: {example.get('category', 'unknown')}[/dim]",
                    title=f"[blue]Demo {i}/{min(3, len(examples))}[/blue]",
                    border_style="blue",
                )
            )

            with console.status("[green]Đang xử lý...[/green]"):
                result = await agent.run(example["query"])

            console.print(Markdown(result.answer[:500]))
            console.print(
                f"[dim]⏱️ {format_duration(result.execution_time)} | "
                f"Tools: {', '.join(result.tools_used) or 'không có'}[/dim]\n"
            )

    asyncio.run(_demo())


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", "-V", help="Hiển thị version"
    ),
) -> None:
    """🤖 AI Agent - Trợ lý thông minh với khả năng suy luận và sử dụng công cụ."""
    if version:
        console.print(f"AI Agent v{VERSION}")
        raise typer.Exit()

    if ctx.invoked_subcommand is None:
        print_banner()
        console.print(
            "[bold yellow]Sử dụng:[/bold yellow]\n"
            "  [cyan]python main.py run --query 'Câu hỏi của bạn'[/cyan]\n"
            "  [cyan]python main.py chat[/cyan]\n"
            "  [cyan]python main.py api[/cyan]\n"
            "  [cyan]python main.py tools[/cyan]\n"
            "  [cyan]python main.py demo[/cyan]\n"
        )
        console.print("[dim]Thêm --help cho thêm thông tin[/dim]")


# ── Entry Point ────────────────────────────────────────────

if __name__ == "__main__":
    app()
