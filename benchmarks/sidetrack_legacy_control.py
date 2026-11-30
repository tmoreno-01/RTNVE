#!/usr/bin/env python3
"""Run the actual existing A1111 installation as a local landscape control."""
from __future__ import annotations
import argparse
import base64
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from favourite_300_triplet import SIDETRACK,NEGATIVE
from reference_match_triplet import write_json

def request(port,path,payload=None,timeout=30):
    data=None if payload is None else json.dumps(payload).encode("utf-8")
    req=urllib.request.Request(f"http://127.0.0.1:{port}/sdapi/v1/{path}",
        data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--port",type=int,default=7862)
    a=p.parse_args()
    exe=a.root/"venv"/"Scripts"/"python.exe"
    for f in (exe,a.root/"launch.py",a.checkpoint,a.root/"extensions"/"sd-webui-animatediff"/"model"/"v3_sd15_mm.ckpt"):
        if not f.is_file(): raise FileNotFoundError(f)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1",a.port))==0:
            raise RuntimeError("Diagnostic port already in use. Close other diagnostic server.")
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/"RTNVE_24C_original_a1111_sidetrack_100f_1280x720_seed114.mp4"
    args=[str(exe),str(a.root/"launch.py"),"--nowebui","--api","--skip-prepare-environment",
          "--xformers","--port",str(a.port),"--ckpt-dir",str(a.checkpoint.parent)]
    generation_dir=(a.out/"a1111_generated").resolve()
    generation_dir.mkdir(exist_ok=True)
    payload=dict(prompt=SIDETRACK,negative_prompt=NEGATIVE,seed=114,steps=20,cfg_scale=5,
        width=1280,height=720,sampler_name="DPM++ 2M SDE",scheduler="Exponential",
        batch_size=1,n_iter=1,styles=[],enable_hr=False,restore_faces=False,
        save_images=True,send_images=True,
        override_settings=dict(sd_model_checkpoint="cyberrealistic_final.safetensors [2209c07b33]",
            sd_vae="Automatic",CLIP_stop_at_last_layers=1,randn_source="GPU",emphasis="Original",
            outdir_samples=str(generation_dir),outdir_txt2img_samples=str(generation_dir)),
        override_settings_restore_afterwards=True,
        alwayson_scripts={"AnimateDiff":{"args":[dict(model="v3_sd15_mm.ckpt",enable=True,
            format=["MP4"],video_length=100,fps=10,loop_number=0,closed_loop="R-P",
            batch_size=16,stride=1,overlap=4,interp="Off",interp_x=1,freeinit_enable=False)]}})
    manifest=dict(name="24C_original_a1111",payload=payload,status="starting",
        note="Actual original A1111 installation; no LoRA, no Topaz. Landscape control, not byte-identical historical recreation.")
    write_json(a.out/"legacy_manifest.json",manifest)
    output_roots=(generation_dir,a.root/"outputs")
    def mp4s():
        return list({f.resolve() for root in output_roots for f in root.rglob("*.mp4")})
    before={str(f):f.stat().st_mtime_ns for f in mp4s()}
    with (a.out/"a1111_console.log").open("wb") as log:
        proc=subprocess.Popen(args,cwd=str(a.root),stdout=log,stderr=subprocess.STDOUT)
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
            print("A1111 ready. Rendering original Sidetrack control at 1280x720.",flush=True)
            manifest["status"]="rendering";write_json(a.out/"legacy_manifest.json",manifest)
            result=request(a.port,"txt2img",payload,timeout=7200)
            info=result.get("info","")
            (a.out/"a1111_generation_info.txt").write_text(str(info),encoding="utf-8")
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
                if tuple(meta.get("size",()))!=(1280,720) or count!=100 or abs(float(meta["fps"])-10)>0.1:
                    raise RuntimeError(f"Unexpected legacy output: {meta}, {count} frames")
            manifest.update(status="complete",video=str(dest),frames=count)
            write_json(a.out/"legacy_manifest.json",manifest)
            print("COMPLETE:",dest,flush=True)
        except Exception as exc:
            manifest.update(status="failed",error=str(exc))
            write_json(a.out/"legacy_manifest.json",manifest)
            raise
        finally:
            # Shut down only the server we launched.
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()

if __name__=="__main__":
    main()
