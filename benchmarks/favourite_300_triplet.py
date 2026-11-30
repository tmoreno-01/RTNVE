#!/usr/bin/env python3
"""Favourite original prompt studies and a controlled orientation diagnostic."""
from __future__ import annotations
import argparse
import gc
import json
import shutil
import time
from pathlib import Path

from reference_match_triplet import encode_static,write_json,WINDOW,STRIDE,LOOP
from stability_200_triplet import render_pass,planned_calls

HIGHERCAR="strange looking people, cars, planes, boats, buses, motorbikes, faces, ( High angle view of people walking around new york city, cctv:1.2),  shattering, ripping apart,vines, tearing"
SIDETRACK="strange looking people, cars driving,( High angle view of people walking around new york city, cctv:1.2),  shattering, ripping apart, destruction, leaves, plants growing, tearing"
WALKING="strange looking people, faces, (mobile phone, armour, swords:1.3), cars,( High angle view of people walking around new york city, cctv:1.2),  shattering, ripping apart, destruction, leaves, vines growing, tearing"
NEGATIVE="nsfw, naked, duplicates, zoom, pan"

def preset(name,source,prompt,seed,original_seed,original_size,*,frames=300,width=1280,height=720):
    return dict(name=name,source=source,prompt=prompt,negative=NEGATIVE,seed=seed,
        original_seed=original_seed,original_size=original_size,original_frames=100,
        frames=frames,width=width,height=height,steps=20,guidance=5.,fps=10,
        context=WINDOW,overlap=4,stride=STRIDE,loop=LOOP,
        dynamic_conditioning=False,weighted_temporal_fusion=False,
        lora=False,regional_masks=False,prompt_travel=False,
        filename=f"RTNVE_{name}_{frames}f_{width}x{height}_loopRP_cfg5_seed{seed}.mp4")

TRIPLET=(
    # Seed 144 at 300f landscape already exists; avoid repeating it.
    preset("21A_highercar_newseed","highercar(1).mp4",HIGHERCAR,5781121,144,[720,1280]),
    preset("21B_sidetrack","sidetrack.mp4",SIDETRACK,114,114,[720,1280]),
    preset("21C_walkingthrough","walkingthrough.mp4",WALKING,51124,51124,[904,1600]),
)
DIAGNOSTIC=(
    preset("22A_landscape_control","highercar(1).mp4",HIGHERCAR,144,144,[720,1280],frames=100),
    preset("22B_portrait_control","highercar(1).mp4",HIGHERCAR,144,144,[720,1280],frames=100,width=720,height=1280),
)

def configuration_report(pipe,a):
    # Read only relevant settings from the old A1111 installations, never
    # overwrite config files or load a different VAE automatically.
    keys=("sd_vae","sd_vae_overrides_per_model_preferences","CLIP_stop_at_last_layers",
          "randn_source","eta_noise_seed_delta","eta_ancestral","s_noise",
          "sigma_min","sigma_max","always_discard_next_to_last_sigma","no_half_vae",
          "sd_vae_encode_method","sd_vae_decode_method","enable_quantization")
    roots=(a.checkpoint.parent.parent.parent,
           Path(r"Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew"))
    old=[]
    for root in dict.fromkeys(roots):
        config=root/"config.json"
        item=dict(path=str(config),exists=config.is_file())
        if config.is_file():
            try:
                raw=json.loads(config.read_text(encoding="utf-8-sig"))
                item["settings"]={k:raw[k] for k in keys if k in raw}
                item["vae_candidates"]=[p.name for p in (root/"models"/"VAE").glob("*") if p.is_file()]
                item["matching_checkpoint_vae"]=[p.name for p in (root/"models"/"Stable-diffusion").glob(a.checkpoint.stem+".vae.*") if p.is_file()]
            except Exception as exc:
                item["error"]=str(exc)
        old.append(item)
    return dict(a1111_current_configs=old,
        note="Current settings are diagnostic only; historical VAE selection not proven.",
        scheduler_class=type(pipe.scheduler).__name__,scheduler_config=dict(pipe.scheduler.config),
        vae_config=dict(pipe.vae.config),text_encoder_config=pipe.text_encoder.config.to_dict())

def main():
    import torch
    import diffusers
    from animatediff_v3 import prepare_model
    from overnight_1000 import progress_status,decode_to_mp4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--motion",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--orientation-diagnostic",action="store_true")
    a=p.parse_args()
    refs=DIAGNOSTIC if a.orientation_diagnostic else TRIPLET
    if a.out is None:
        a.out=Path("benchmarks/results")/("orientation_100f_diagnostic" if a.orientation_diagnostic else "favourite_300f_triplet")
    for path in (a.checkpoint,a.motion):
        if not path.is_file():
            raise FileNotFoundError(path)
    a.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.out).free<2*1024**3:
        raise RuntimeError("At least 2 GiB free disk required")
    a.width,a.height,a.fps,a.vae_slicing=1280,720,10,True
    manifest=dict(tests=list(refs),results=[],checkpoint=str(a.checkpoint),motion=str(a.motion),
        torch=torch.__version__,diffusers=diffusers.__version__,
        notes="Exact original positive/negative text excluding old LoRA tags. Native single-pass diffusion, no post-grade or Topaz. 21A uses a new seed to avoid repeating an existing render. Diagnostic pair holds all inputs except width/height constant.")
    file=a.out/"triplet_manifest.json"
    write_json(file,manifest)
    progress_status(a.out,"loading")
    pipe=prepare_model(a)
    write_json(a.out/"pipeline_diagnostic.json",configuration_report(pipe,a))
    enc={}
    for ref in refs:
        if ref["prompt"] not in enc:
            plain,pos,neg=encode_static(pipe,ref)
            enc[ref["prompt"]]=([pos,pos,pos],neg)
            print("VALIDATED PROMPT:",plain,flush=True)
    progress_status(a.out,"preflight")
    for ref in refs:
        pos,neg=enc[ref["prompt"]]
        probe,_,_=render_pass(pipe,ref,pos,neg,WINDOW,1,lambda i,n:None)
        del probe
        gc.collect();torch.cuda.empty_cache()
        print("PREFLIGHT PASS:",ref["name"],flush=True)
    failures=0
    for index,ref in enumerate(refs,1):
        n=ref["frames"]
        out=a.out/ref["name"]
        out.mkdir(exist_ok=True)
        row=dict(ref,planned_unet_calls=planned_calls(n,ref["steps"],ref["overlap"]))
        write_json(out/"run_manifest.json",row)
        started=time.monotonic()
        latent=None
        print(f"TEST {index}/{len(refs)}: {ref['name']}",flush=True)
        def report(i,total):
            elapsed=time.monotonic()-started
            print(f"{ref['name']} | DENOISE {i}/{total} | {elapsed/60:.1f} min",flush=True)
            progress_status(out,"denoising",step=i,total=total,info={"elapsed_seconds":elapsed})
            progress_status(a.out,"denoising",step=i,total=total,info={"clip":index,"clips":len(refs)})
        try:
            torch.cuda.reset_peak_memory_stats()
            progress_status(out,"denoising",step=0,total=ref["steps"])
            pos,neg=enc[ref["prompt"]]
            latent,count,history=render_pass(pipe,ref,pos,neg,n,ref["steps"],report)
            seconds=time.monotonic()-started
            peak=torch.cuda.max_memory_allocated()/2**30
            torch.save(latent.cpu(),out/"completed_latents.pt")
            destination=out/ref["filename"]
            progress_status(out,"encoding",step=0,total=n)
            decode_to_mp4(pipe,latent,destination,ref["fps"],lambda i,total:progress_status(out,"encoding",step=i,total=total))
            row.update(video=str(destination),latent_denoising_seconds=seconds,total_seconds=time.monotonic()-started,
                peak_allocated_gib=peak,unet_forward_calls=count,status="complete")
            write_json(out/"completed_results.json",row)
            progress_status(out,"complete",step=n,total=n,info={"video":str(destination)})
            print("COMPLETE:",destination,flush=True)
        except Exception as exc:
            failures+=1
            row.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            write_json(out/"failed_results.json",row)
            progress_status(out,"failed",info={"error":row["error"]})
            print("FAILED:",row["error"],flush=True)
        finally:
            del latent
            gc.collect();torch.cuda.empty_cache()
        manifest["results"].append(row)
        write_json(file,manifest)
    progress_status(a.out,"complete" if not failures else "completed_with_errors",step=len(refs),total=len(refs),info={"failures":failures})
    if failures:
        raise SystemExit(f"{failures} test(s) failed. See triplet_manifest.json.")
    print("ALL TESTS COMPLETE:",a.out,flush=True)

if __name__=="__main__":
    main()
