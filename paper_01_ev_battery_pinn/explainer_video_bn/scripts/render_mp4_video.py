import asyncio
import base64
import json
import os
import subprocess
import time
from playwright.async_api import async_playwright

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e8d582e1-8bdf-4139-a338-ab0e67559a7e"
SCRATCH_DIR = os.path.join(ART_DIR, "scratch")
HTML_PATH = os.path.join(ART_DIR, "paper_01_motion_explainer.html")

OUT_MP4_REPO = "/home/antigravity/Ah-Alamgir/paper/paper_01_ev_battery_pinn/paper_01_motion_video_bn.mp4"
OUT_MP4_ART = os.path.join(ART_DIR, "paper_01_motion_video_bn.mp4")

FPS = 4  # 4 frames per second deterministic canvas capture -> crisp 295s MP4 in ~35s

async def main():
    t0 = time.time()
    with open(os.path.join(SCRATCH_DIR, "scenes_meta.json"), "r", encoding="utf-8") as f:
        scenes = json.load(f)

    # First concatenate all 7 MP3 files into a single master audio track
    concat_list_path = os.path.join(SCRATCH_DIR, "audio_concat.txt")
    with open(concat_list_path, "w", encoding="utf-8") as cf:
        for sc in scenes:
            cf.write(f"file '{sc['mp3_path']}'\n")

    master_audio = os.path.join(SCRATCH_DIR, "master_voiceover_bn.aac")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list_path,
        "-c:a", "aac", "-b:a", "128k", master_audio
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Master audio created in {time.time() - t0:.1f}s")

    # Launch headless Chromium and stream PNG frames from #motionCanvas into ffmpeg
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "image2pipe",
        "-vcodec", "png",
        "-r", str(FPS),
        "-i", "-",
        "-i", master_audio,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-r", "24",
        "-c:a", "copy",
        "-shortest",
        OUT_MP4_ART
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1360, "height": 860})
        await page.goto(f"file://{HTML_PATH}", wait_until="load")

        total_frames = 0
        for s_idx, sc in enumerate(scenes):
            dur = sc["duration_s"]
            n_frames = max(1, int(round(dur * FPS)))
            for f_i in range(n_frames):
                t_sec = min(dur, f_i / FPS)
                b64_png = await page.evaluate(
                    """([sIdx, tSec]) => {
                        window.__renderFrameForVideo(sIdx, tSec);
                        const c = document.getElementById('motionCanvas');
                        return c.toDataURL('image/png').split(',')[1];
                    }""",
                    [s_idx, t_sec]
                )
                proc.stdin.write(base64.b64decode(b64_png))
                total_frames += 1
            print(f"Rendered Scene {sc['id']} ({n_frames} frames, {dur:.1f}s) - elapsed {time.time() - t0:.1f}s")

        await browser.close()

    proc.stdin.close()
    proc.wait()

    # Copy to paper_01 directory as well
    subprocess.run(["cp", "-f", OUT_MP4_ART, OUT_MP4_REPO], check=True)
    print(f"MP4 Video successfully created! Total frames: {total_frames}, wall time: {time.time() - t0:.1f}s")
    print(f"Artifact MP4: {OUT_MP4_ART} ({os.path.getsize(OUT_MP4_ART) / (1024*1024):.2f} MB)")
    print(f"Repo MP4:     {OUT_MP4_REPO}")

if __name__ == "__main__":
    asyncio.run(main())
