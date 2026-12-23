"""Unscripted Full-Duplex Autonomous Web Control runner with single & dual-model HUD comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ..mall_app import CATALOG, MallFixtureServer
from ..minicpmo.agent_server import MiniCPMODuplexAgentServer
from ..minicpmo.duplex_engine import DEFAULT_MINICPMO_MODEL_ID, DuplexTrackMode, MiniCPMOStreamEngine
from ..minicpmo.stream_decoder import DuplexWindowConfig
from ..vlm import DEFAULT_MODEL_ID, LocalVLMEngine
from .agent_server import DuplexAgentServer, short_model_name
from .browser_node import DuplexBrowserNode

console = Console()


async def run_duplex_bare_test(
    *,
    backend: Literal["qwen", "minicpmo"],
    duplex_mode: DuplexTrackMode,
    model_a_id: str,
    model_b_id: str | None,
    driver: Literal["a", "b"],
    catalog_seed: str,
    target_seed: str | None,
    num_targets: int,
    max_steps: int,
    max_width: int,
    overview_slices: int,
    hd_slices: int,
    scale_resolution: int,
    kv_high: int,
    kv_low: int,
    max_units: int,
    listen_prob_scale: float,
    json_guide: bool,
    headless: bool,
    video_path: str | None,
    interrupt_after_sec: float | None,
    interrupt_text: str | None,
    audio_file: str | None,
    audio_at: float | None,
    enable_mic: bool,
) -> int:
    rng = random.Random(target_seed) if target_seed is not None else random.Random()
    picked = rng.sample(CATALOG, k=num_targets)
    target_names = [item["name"] for item in picked]
    expected_total = sum(int(item["price"]) for item in picked)

    goal_text = (
        f"在当前网页中找出以下 {num_targets} 件商品并全部加入购物车："
        f"{'、'.join(target_names)}。全部加购完成后，打开购物车去结算并完成支付，看到支付成功后再结束。"
    )

    dual_mode = bool(model_b_id) and backend == "qwen"
    pinned_banner = "  ·  ".join(target_names)

    console.rule("[bold cyan]DeepDive Pure Full-Duplex Autonomous Control[/bold cyan]")
    console.print(f"Backend: [bold magenta]{backend}[/bold magenta]" + (f" ({duplex_mode})" if backend == "minicpmo" else ""))
    console.print(f"Model A: [bold cyan]{model_a_id}[/bold cyan]")
    if dual_mode and model_b_id:
        console.print(f"Model B: [bold yellow]{model_b_id}[/bold yellow]  |  Driver: [bold]{driver.upper()}[/bold]")
    if backend == "minicpmo":
        console.print(
            f"Catalog Seed: [bold]{catalog_seed}[/bold] | Target Seed: [bold]{target_seed or 'random'}[/bold] | "
            f"slices={overview_slices}/{hd_slices} | KV window={kv_low}..{kv_high} ({max_units} units)"
        )
    else:
        console.print(f"Catalog Seed: [bold]{catalog_seed}[/bold] | Target Seed: [bold]{target_seed or 'random'}[/bold] | max_width={max_width}")
    console.print(f"Randomly Selected Targets: [bold yellow]{' | '.join(target_names)}[/bold yellow] (expected ¥{expected_total})")

    minicpm_server: MiniCPMODuplexAgentServer | None = None
    if backend == "minicpmo":
        win_cfg = DuplexWindowConfig(
            sliding_window_mode="basic",
            basic_window_high_tokens=kv_high,
            basic_window_low_tokens=kv_low,
            max_units=max_units,
        )
        stream_engine = MiniCPMOStreamEngine(
            model_id=model_a_id,
            duplex_mode=duplex_mode,
            window_config=win_cfg,
            listen_prob_scale=listen_prob_scale,
            json_prefix_guide=json_guide,
            scale_resolution=scale_resolution,
        )
        with console.status(f"Loading MiniCPM-o ({short_model_name(model_a_id)})..."):
            stream_engine.ensure_loaded()
        warm_a = stream_engine.warmup()
        console.print(
            f"[green]MiniCPM-o streaming engine ready[/green] "
            f"(load={stream_engine.load_ms:.0f}ms, warmup={warm_a:.0f}ms, mode={duplex_mode})"
        )
        agent_server: Any = await MiniCPMODuplexAgentServer(
            engine=stream_engine,
            max_steps=max_steps,
            overview_slices=overview_slices,
            hd_slices=hd_slices,
        ).start()
        minicpm_server = agent_server
    else:
        vlm_a = LocalVLMEngine(model_id=model_a_id, default_max_width=max_width)
        with console.status(f"Loading Model A ({short_model_name(model_a_id)})..."):
            vlm_a.ensure_loaded()
        warm_a = vlm_a.warmup()
        console.print(f"[green]Model A ready[/green] (load={vlm_a.load_ms:.0f}ms, warmup={warm_a:.0f}ms)")

        vlm_b: LocalVLMEngine | None = None
        if model_b_id:
            vlm_b = LocalVLMEngine(model_id=model_b_id, default_max_width=max_width)
            with console.status(f"Loading Model B ({short_model_name(model_b_id)})..."):
                vlm_b.ensure_loaded()
            warm_b = vlm_b.warmup()
            console.print(f"[green]Model B ready[/green] (load={vlm_b.load_ms:.0f}ms, warmup={warm_b:.0f}ms)")

        agent_server = await DuplexAgentServer(
            vlm=vlm_a,
            vlm_b=vlm_b,
            driver=driver,
            max_width=max_width,
            max_steps=max_steps,
        ).start()

    mall = MallFixtureServer().start()
    pos_map = mall.get_positions_for_seed(catalog_seed, target_names)
    console.print(
        "  [dim]Ground-truth feed positions (20 items, 6/page, NOT given to AI): "
        + ", ".join(f"{name}=#{pos}" for name, pos in sorted(pos_map.items(), key=lambda x: x[1]))
        + "[/dim]"
    )
    console.print(f"Full-Duplex WebSocket Server listening at [cyan]{agent_server.ws_url}[/cyan]")

    node = DuplexBrowserNode(headless=headless, dual_hud=dual_mode)
    saved_mp4: Path | None = None
    try:
        await node.start_browser(
            f"{mall.base_url}/mall?seed={catalog_seed}",
            record_video=bool(video_path),
            pinned_goal=pinned_banner,
        )

        scheduled: list[tuple[float, str]] = []
        if interrupt_after_sec is not None and interrupt_text:
            scheduled.append((interrupt_after_sec, interrupt_text))

        scheduled_audio: list[tuple[float, str]] = []
        if audio_file:
            scheduled_audio.append((audio_at if audio_at is not None else 3.0, audio_file))

        result = await node.run_session(
            agent_server.ws_url,
            initial_goal=goal_text,
            scheduled_directives=scheduled,
            scheduled_audio=scheduled_audio,
            enable_mic=enable_mic,
            timeout_sec=240.0,
        )
    finally:
        saved_mp4 = await node.close_browser(output_mp4=video_path)
        await agent_server.stop()
        mall.stop()

    console.rule("[bold]Duplex Execution Trace[/bold]")
    for st in result.steps:
        drift = st.executed_at_frame_id - st.based_on_frame_id
        drift_tag = f" [yellow]drift=+{drift}f[/yellow]" if drift > 0 else ""
        if st.model_a and st.model_b:
            ag_str = "[green]AGREE[/green]" if st.agreed else "[red]DIVERGE[/red]"
            console.print(
                f"  #{st.cmd_id:02d} {ag_str}  frame=#{st.based_on_frame_id}->#{st.executed_at_frame_id}{drift_tag}\n"
                f"      [cyan][A:{st.model_a.model_name:14s} {'DRV' if st.model_a.role=='driver' else 'SHD'} {st.model_a.vlm_ms:5.0f}ms][/cyan] "
                f"[bold]{st.model_a.action:6s}[/bold] {escape(json.dumps(st.model_a.params, ensure_ascii=False))} | {escape(st.model_a.thought)}\n"
                f"      [yellow][B:{st.model_b.model_name:14s} {'DRV' if st.model_b.role=='driver' else 'SHD'} {st.model_b.vlm_ms:5.0f}ms][/yellow] "
                f"[bold]{st.model_b.action:6s}[/bold] {escape(json.dumps(st.model_b.params, ensure_ascii=False))} | {escape(st.model_b.thought)}"
            )
        else:
            console.print(
                f"  #{st.cmd_id:02d} [bold]{st.action:6s}[/bold] "
                f"{escape(json.dumps(st.params, ensure_ascii=False))}  "
                f"vlm={st.vlm_ms:.0f}ms act={st.action_ms:.0f}ms "
                f"frame=#{st.based_on_frame_id}->#{st.executed_at_frame_id}{drift_tag}\n"
                f"      [cyan]thought:[/cyan] {escape(st.thought)}\n"
                f"      [dim]memory : {escape(st.memory)}[/dim]"
            )

    console.rule("[bold]Honest Ground-Truth Audit[/bold]")
    orders = [o for o in mall.orders if o["seed"] == catalog_seed]
    exact_match = False
    if not orders:
        console.print(
            f"[bold red]OUTCOME={result.outcome} | NO ORDER SUBMITTED[/bold red] — {escape(result.summary)}"
        )
    else:
        order = orders[-1]
        bought = sorted(i["name"] for i in order["items"])
        expected = sorted(target_names)
        exact_match = bought == expected and int(order["total"]) == expected_total
        if exact_match:
            console.print(
                f"[bold green]OUTCOME={result.outcome} | EXACT ORDER MATCH[/bold green]: "
                f"{order['order_id']} items={bought} total=¥{order['total']}"
            )
        else:
            console.print(
                f"[bold red]OUTCOME={result.outcome} | ORDER MISMATCH[/bold red]:\n"
                f"  Bought  : {bought} (¥{order['total']})\n"
                f"  Expected: {expected} (¥{expected_total})"
            )

    summary = Table(title="Full-Duplex Telemetry")
    summary.add_column("Metric")
    summary.add_column("Value")
    summary.add_row("Outcome", result.outcome)
    summary.add_row("Exact Order Match", "YES" if exact_match else "NO")
    summary.add_row("Total Steps", str(len(result.steps)))
    summary.add_row("Total Wall Time", f"{result.total_ms / 1000:.2f} s")
    summary.add_row("Upstream Frames Pushed", str(result.frames_pushed))
    summary.add_row("Stale-Frame Events", str(result.stale_frame_events))

    if dual_mode and result.steps:
        a_ms = [s.model_a.vlm_ms for s in result.steps if s.model_a]
        b_ms = [s.model_b.vlm_ms for s in result.steps if s.model_b]
        ag_list = [s.agreed for s in result.steps if s.agreed is not None]
        if a_ms:
            summary.add_row(f"Model A Avg Latency ({short_model_name(model_a_id)})", f"{sum(a_ms)/len(a_ms):.0f} ms")
        if b_ms and model_b_id:
            summary.add_row(f"Model B Avg Latency ({short_model_name(model_b_id)})", f"{sum(b_ms)/len(b_ms):.0f} ms")
        if ag_list:
            summary.add_row("Agreement Rate (A vs B)", f"{sum(1 for x in ag_list if x)}/{len(ag_list)} ({100*sum(1 for x in ag_list if x)/len(ag_list):.0f}%)")

    if minicpm_server is not None and minicpm_server.last_session_stats:
        ms = minicpm_server.last_session_stats
        summary.add_row("Duplex Track Mode", str(ms.get("duplex_mode")))
        summary.add_row("Avg Vision / Prefill / Decode", f"{ms['avg_vision_ms']:.0f} / {ms['avg_prefill_ms']:.0f} / {ms['avg_decode_ms']:.0f} ms")
        summary.add_row("Avg Tick Total", f"{ms['avg_total_ms']:.0f} ms")
        summary.add_row("Listen / Speak / JSON-OK Ticks", f"{ms['listen_ticks']} / {ms['speak_ticks']} / {ms['json_ok_ticks']}")
        summary.add_row("Final KV Tokens", str(ms["final_kv_tokens"]))
        summary.add_row("Sliding Window Evictions", f"{ms['sliding_events']} events ({ms['dropped_units']} units, {ms['dropped_tokens']} tok)")
        if ms.get("audio_chunks_rx"):
            summary.add_row("Audio Chunks Received", str(ms["audio_chunks_rx"]))

    if saved_mp4:
        summary.add_row("Annotated Video", str(saved_mp4.resolve()))
    console.print(summary)

    return 0 if exact_match else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepDive Zero-Prior Full-Duplex Autonomous Web E2E")
    parser.add_argument("--backend", choices=["auto", "qwen", "minicpmo"], default="auto", help="Inference backend (auto detects MiniCPM-o from --model)")
    parser.add_argument("--duplex-mode", choices=["kv_stream", "native_duplex"], default="kv_stream", help="MiniCPM-o streaming track mode")
    parser.add_argument("--model", "--model-a", dest="model_a", default=None, help="Model A HuggingFace MLX repo ID")
    parser.add_argument("--model-b", default=None, help="Optional Model B repo ID for live side-by-side HUD comparison")
    parser.add_argument("--driver", choices=["a", "b"], default=None, help="Which model drives the browser when --model-b is set (default: b if --model-b set, else a)")
    parser.add_argument("--catalog-seed", default=None, help="Random seed for mall product order (default: random)")
    parser.add_argument("--target-seed", default=None, help="Random seed for choosing target products (default: random)")
    parser.add_argument("--num-targets", type=int, default=3, help="How many random products to buy")
    parser.add_argument("--max-steps", type=int, default=25, help="Max autonomous steps")
    parser.add_argument("--max-width", type=int, default=800, help="Max image width for Qwen VLM")
    parser.add_argument("--overview-slices", type=int, default=1, help="MiniCPM-o default slices per observation frame (1=64 tokens)")
    parser.add_argument("--hd-slices", type=int, default=1, help="MiniCPM-o HD slices for precision grounding / NO_CHG retry (1=single high-res 64-tok frame)")
    parser.add_argument("--scale-resolution", type=int, default=728, help="MiniCPM-o SigLIP2 scale resolution (448..980, always 64 tokens/slice)")
    parser.add_argument("--kv-high", type=int, default=8000, help="MiniCPM-o KV sliding window high-water token threshold")
    parser.add_argument("--kv-low", type=int, default=6000, help="MiniCPM-o KV sliding window low-water target tokens")
    parser.add_argument("--max-units", type=int, default=24, help="MiniCPM-o max retained streaming units before eviction")
    parser.add_argument("--listen-prob-scale", type=float, default=1.0, help="MiniCPM-o native_duplex <|listen|> probability scale")
    parser.add_argument("--json-guide", action="store_true", help="Prefix-guide native_duplex <|speak|> with '{' for JSON output")
    parser.add_argument("--headed", action="store_true", help="Show live Chrome window")
    parser.add_argument("--video", default=None, help="Output MP4 path")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 recording")
    parser.add_argument("--interrupt-at", type=float, default=None, help="Seconds after start to inject mid-flight directive")
    parser.add_argument("--interrupt-text", default=None, help="Mid-flight user directive text")
    parser.add_argument("--audio-file", default=None, help="Optional WAV file streamed as 16kHz PCM audio chunks")
    parser.add_argument("--audio-at", type=float, default=None, help="Seconds after start to begin streaming --audio-file")
    parser.add_argument("--mic", action="store_true", help="Stream live 16kHz microphone audio chunks upstream")
    args = parser.parse_args()

    resolved_backend: Literal["qwen", "minicpmo"]
    if args.backend == "auto":
        if args.model_a and "minicpm" in args.model_a.lower():
            resolved_backend = "minicpmo"
        else:
            resolved_backend = "qwen"
    else:
        resolved_backend = args.backend

    model_a = args.model_a or (DEFAULT_MINICPMO_MODEL_ID if resolved_backend == "minicpmo" else DEFAULT_MODEL_ID)
    driver: Literal["a", "b"] = args.driver or ("b" if args.model_b else "a")
    cat_seed = args.catalog_seed or str(int(time.time()) % 100000)
    if resolved_backend == "minicpmo":
        default_vid = f"reports/videos/minicpmo_{args.duplex_mode}_cat{cat_seed}.mp4"
    else:
        default_vid = f"reports/videos/duplex_compare_cat{cat_seed}.mp4" if args.model_b else f"reports/videos/duplex_cat{cat_seed}.mp4"
    vid = None if args.no_video else (args.video or default_vid)

    rc = asyncio.run(
        run_duplex_bare_test(
            backend=resolved_backend,
            duplex_mode=args.duplex_mode,
            model_a_id=model_a,
            model_b_id=args.model_b,
            driver=driver,
            catalog_seed=cat_seed,
            target_seed=args.target_seed,
            num_targets=args.num_targets,
            max_steps=args.max_steps,
            max_width=args.max_width,
            overview_slices=args.overview_slices,
            hd_slices=args.hd_slices,
            scale_resolution=args.scale_resolution,
            kv_high=args.kv_high,
            kv_low=args.kv_low,
            max_units=args.max_units,
            listen_prob_scale=args.listen_prob_scale,
            json_guide=args.json_guide,
            headless=not args.headed,
            video_path=vid,
            interrupt_after_sec=args.interrupt_at,
            interrupt_text=args.interrupt_text,
            audio_file=args.audio_file,
            audio_at=args.audio_at,
            enable_mic=args.mic,
        )
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
