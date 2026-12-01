#!/usr/bin/env python3
"""Run the actual existing A1111 installation as a local landscape control."""
from __future__ import annotations
import argparse
import base64
import json
import os
import threading
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from favourite_300_triplet import SIDETRACK,NEGATIVE
from reference_match_triplet import write_json
from sidetrack_temporal import HIGH_RES_TESTS,final_preset

def request(port,path,payload=None,timeout=30):
    data=None if payload is None else json.dumps(payload).encode("utf-8")
    req=urllib.request.Request(f"http://127.0.0.1:{port}/sdapi/v1/{path}",
        data=data,headers={"Content-Type":"application/json"})
    # Never route local render requests through a configured HTTP proxy.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req,timeout=timeout) as response:
        return json.load(response)

def relay_console(proc,log):
    """Stream child output, including carriage-return progress, to log and console."""
    for line in proc.stdout:
        log.write(line)
        log.flush()
        try:
            print(line,end="",flush=True)
        except UnicodeEncodeError:
            encoding=sys.stdout.encoding or "utf-8"
            print(line.encode(encoding,errors="replace").decode(encoding),end="",flush=True)

def monitor_render(port,stop,proc,label="24C"):
    started=time.monotonic()
    while not stop.wait(5):
        if proc.poll() is not None:
            return
        elapsed=int(time.monotonic()-started)
        try:
            data=request(port,"progress?skip_current_image=true",timeout=4)
            state=data.get("state",{})
            steps=state.get("sampling_steps",0)
            step=state.get("sampling_step",0)
            job=state.get("job") or ""
            if steps and (job or step):
                percent=float(data.get("progress",0))*100
                print(f"[{label}] {percent:.1f}% | denoising {step}/{steps} | elapsed {elapsed}s | {job}",flush=True)
            else:
                print(f"[{label}] Render request active; awaiting denoising or video encoding | elapsed {elapsed}s",flush=True)
        except (OSError,ValueError) as exc:
            print(f"[{label}] Progress endpoint unavailable ({type(exc).__name__}); request still active | elapsed {elapsed}s",flush=True)

def legacy_variant(dense_overlap=False,high_resolution=False):
    if high_resolution:
        ref=HIGH_RES_TESTS[0]
        return dict(label="26A",name="26A_original_a1111_dense_overlap",
                    width=ref["width"],height=ref["height"],frames=ref["frames"],
                    seed=ref["seed"],overlap=ref["overlap"])
    return dict(label="25A" if dense_overlap else "24C",
        name="25A_original_a1111_dense_overlap" if dense_overlap else "24C_original_a1111",
        width=1280,height=720,frames=100,seed=114,overlap=8 if dense_overlap else 4)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--port",type=int,default=7862)
    p.add_argument("--dense-overlap",action="store_true",help="25A: original A1111 with context16 overlap8")
    p.add_argument("--high-resolution",action="store_true",help="26A: original A1111, native 1536x864, 16/8, seed1889")
    p.add_argument("--final-pair",type=int,choices=(1,2,3),help="Render one 300-frame production A1111 pair member")
    a=p.parse_args()
    if a.final_pair and (a.high_resolution or a.dense_overlap):
        p.error("--final-pair is a separate preset")
    variant=legacy_variant(a.dense_overlap,a.high_resolution)
    if a.final_pair:
        variant=dict(final_preset(a.final_pair,"A1111"),label=f"FINAL_{a.final_pair:02d}_A1111")
    label,name=variant["label"],variant["name"]
    width,height,frames,seed,overlap=(variant[k] for k in ("width","height","frames","seed","overlap"))
    exe=a.root/"venv"/"Scripts"/"python.exe"
    for f in (exe,a.root/"launch.py",a.checkpoint,a.root/"extensions"/"sd-webui-animatediff"/"model"/"v3_sd15_mm.ckpt"):
        if not f.is_file(): raise FileNotFoundError(f)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1",a.port))==0:
            raise RuntimeError("Diagnostic port already in use. Close other diagnostic server.")
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/f"RTNVE_{name}_sidetrack_{frames}f_{width}x{height}_seed{seed}.mp4"
    if a.final_pair:
        dest=a.out/variant["filename"]
    args=[str(exe),"-u",str(a.root/"launch.py"),"--nowebui","--api","--skip-prepare-environment",
          "--xformers","--server-name","127.0.0.1","--port",str(a.port),"--ckpt-dir",str(a.checkpoint.parent)]
    generation_dir=(a.out/"a1111_generated").resolve()
    generation_dir.mkdir(exist_ok=True)
    payload=dict(prompt=variant.get("prompt",SIDETRACK),negative_prompt=variant.get("negative",NEGATIVE),seed=seed,steps=20,cfg_scale=5,
        width=width,height=height,sampler_name="DPM++ 2M SDE",scheduler="Exponential",
        batch_size=1,n_iter=1,styles=[],enable_hr=False,restore_faces=False,
        save_images=True,send_images=not bool(a.final_pair),
        override_settings=dict(sd_model_checkpoint="cyberrealistic_final.safetensors [2209c07b33]",
            sd_vae="Automatic",CLIP_stop_at_last_layers=1,randn_source="GPU",emphasis="Original",
            outdir_samples=str(generation_dir),outdir_txt2img_samples=str(generation_dir)),
        override_settings_restore_afterwards=True,
        alwayson_scripts={"AnimateDiff":{"args":[dict(model="v3_sd15_mm.ckpt",enable=True,
            format=["MP4"],video_length=frames,fps=10,loop_number=0,closed_loop="R-P",
            batch_size=16,stride=1,overlap=overlap,interp="Off",interp_x=1,freeinit_enable=False)]}})
    manifest=dict(name=name,payload=payload,status="starting",
        note="Actual original A1111 installation; no LoRA, no Topaz. Landscape control, not byte-identical historical recreation.")
    write_json(a.out/"legacy_manifest.json",manifest)
    output_roots=(generation_dir,a.root/"outputs")
    def mp4s():
        return list({f.resolve() for root in output_roots for f in root.rglob("*.mp4")})
    before={str(f):f.stat().st_mtime_ns for f in mp4s()}
    env=os.environ.copy()
    env["PYTHONUNBUFFERED"]="1"
    env["PYTHONIOENCODING"]="utf-8"
    # launch.py also reads COMMANDLINE_ARGS; use only the explicit local arguments above.
    env.pop("COMMANDLINE_ARGS",None)
    with (a.out/"a1111_console.log").open("w",encoding="utf-8",buffering=1) as log:
        proc=subprocess.Popen(args,cwd=str(a.root),env=env,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
        relay=threading.Thread(target=relay_console,args=(proc,log),daemon=True)
        relay.start()
        stop=threading.Event()
        monitor=None
        try:
            deadline=time.monotonic()+360
            while True:
                if proc.poll() is not None: raise RuntimeError("Old A1111 exited; see a1111_console.log")
                try:
                    scripts=request(a.port,"scripts",timeout=3)
                    break
                except (OSError,ValueError):
                    if time.monotonic()>deadline: raise RuntimeError("A1111 startup timeout; see log")
                    time.sleep(3)
            if not any("animatediff" in s.lower() for s in scripts.get("txt2img",[])):
                raise RuntimeError("AnimateDiff script missing from original A1111 API")
            samplers=request(a.port,"samplers")
            if not any(s["name"]=="DPM++ 2M SDE" for s in samplers):
                raise RuntimeError("Original sampler unavailable")
            print(f"A1111 ready. Rendering {label} at {width}x{height}, seed {seed}, context 16/{overlap}.",flush=True)
            manifest["status"]="rendering";write_json(a.out/"legacy_manifest.json",manifest)
            monitor=threading.Thread(target=monitor_render,args=(a.port,stop,proc,label),daemon=True)
            monitor.start()
            try:
                result=request(a.port,"txt2img",payload,timeout=14400 if a.final_pair else 7200)
            finally:
                stop.set()
                monitor.join(timeout=6)
            print(f"[{label}] Generation request finished; validating saved video.",flush=True)
            info=result.get("info","")
            (a.out/"a1111_generation_info.txt").write_text(str(info),encoding="utf-8")
            # Production saves to disk without returning hundreds of base64 images.
            # AnimateDiff can return an MP4 or save it to its own output tree.
            found=False
            for item in result.get("images",[]):
                if not isinstance(item,str): continue
                try: raw=base64.b64decode(item.split(",",1)[-1],validate=True)
                except ValueError: continue
                if raw[4:8]==b"ftyp":
                    dest.write_bytes(raw);found=True;break
            if not found:
                import shutil
                changed=[f for f in mp4s() if before.get(str(f))!=f.stat().st_mtime_ns]
                if len(changed)!=1:
                    raise RuntimeError(f"Expected one new MP4, got {len(changed)}. Inspect original outputs and console log.")
                shutil.copy2(changed[0],dest)
            # Validate actual clip, not a still or different video.
            import imageio.v3 as iio
            import imageio.v2 as iio2
            with iio2.get_reader(str(dest)) as reader:
                meta=reader.get_meta_data()
                count=reader.count_frames()
                if tuple(meta.get("size",()))!=(width,height) or count!=frames or abs(float(meta["fps"])-10)>0.1:
                    raise RuntimeError(f"Unexpected legacy output: {meta}, {count} frames")
            manifest.update(status="complete",video=str(dest),frames=count)
            write_json(a.out/"legacy_manifest.json",manifest)
            print("COMPLETE:",dest,flush=True)
        except Exception as exc:
            manifest.update(status="failed",error=str(exc))
            write_json(a.out/"legacy_manifest.json",manifest)
            raise
        finally:
            stop.set()
            # Shut down only the server we launched.
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
            relay.join(timeout=10)
            if not relay.is_alive():
                proc.stdout.close()

if __name__=="__main__":
    main()
