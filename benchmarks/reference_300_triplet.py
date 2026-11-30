#!/usr/bin/env python3
"""300-frame native 720p reference studies; no LoRAs, no resizing."""
from __future__ import annotations
import argparse
import gc
import shutil
import time
from pathlib import Path

from reference_match_triplet import encode_static,write_json,WIDTH,HEIGHT,FPS,WINDOW,STRIDE,LOOP
from stability_200_triplet import render_pass,planned_calls,FUSION_WEIGHTS

FRAMES,STEPS,CFG=300,20,6.0
# Taken from the two supplied original MP4 comment tags, omitting inactive LoRAs.
MEDIUM="people walking, cars driving,( medium angle view of people walking around new york city, cctv:1.4),  shattering, ripping apart, glass shattering,"
HIGH="people walking, cars driving,( High angle view of people walking around new york city, cctv:1.4),  shattering, ripping apart, glass shattering,"
COLOUR="deep blue shadows, red and amber highlights, moody contrast"
ANCHOR="people walking, cars driving,( medium angle view of people walking around new york city, cctv:1.4), recognisable cars and pedestrians, "+COLOUR
BALANCED=MEDIUM+" "+COLOUR
SURREAL=MEDIUM+" fragmented reflections, "+COLOUR
KEYS=((0,.35,.65,0.),(6,.25,.65,.10),(13,.15,.55,.30),(19,.10,.45,.45))

def reference_weights(step):
    if not 0<=step<STEPS:
        raise ValueError("Invalid denoising step")
    for a,b in zip(KEYS,KEYS[1:]):
        if a[0]<=step<=b[0]:
            t=(step-a[0])/(b[0]-a[0])
            return tuple(x+(y-x)*t for x,y in zip(a[1:],b[1:]))
    raise RuntimeError("Uncovered denoising step")

def preset(name,source,seed,overlap,prompt,dynamic=False):
    phases=dict(anchor=ANCHOR,balanced=BALANCED,surreal=SURREAL) if dynamic else dict(anchor=prompt,balanced=prompt,surreal=prompt)
    return dict(name=name,source=source,seed=seed,frames=FRAMES,steps=STEPS,
        guidance=CFG,width=WIDTH,height=HEIGHT,fps=FPS,context=WINDOW,overlap=overlap,
        stride=STRIDE,loop=LOOP,prompt=prompt,negative="nsfw",
        dynamic_conditioning=dynamic,weighted_temporal_fusion=dynamic,positive_phases=phases,
        lora=False,regional_masks=False,prompt_travel=False,
        filename=f"RTNVE_{name}_300f_1280x720_loopRP_cfg6_seed{seed}.mp4")

TRIPLET=(
    preset("20A_medium_reference","00004-5781121.mp4",5781121,6,MEDIUM),
    preset("20B_high_reference","00001-711342.mp4",711342,4,HIGH),
    preset("20C_chromatic_stability","00004-5781121.mp4",5781121,6,BALANCED,True),
)

def main():
    import torch
    import diffusers
    from animatediff_v3 import prepare_model
    from overnight_1000 import progress_status,decode_to_mp4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--motion",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("benchmarks/results/reference_300f_triplet"))
    a=p.parse_args()
    for path in (a.checkpoint,a.motion):
        if not path.is_file():
            raise FileNotFoundError(path)
    a.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.out).free<2*1024**3:
        raise RuntimeError("At least 2 GiB free disk required")
    a.width,a.height,a.fps,a.vae_slicing=WIDTH,HEIGHT,FPS,True
    schedule=[list(reference_weights(i)) for i in range(STEPS)]
    manifest=dict(tests=list(TRIPLET),results=[],checkpoint=str(a.checkpoint),motion=str(a.motion),
        torch=torch.__version__,diffusers=diffusers.__version__,phase_order=["anchor","balanced","surreal"],
        notes="A/B use the supplied reference prompts, seeds, CFG and overlaps, adapted to 300 frames at native 720p; C tests mild chromatic prompting with reference-led dynamic conditioning and weighted fusion. No LoRAs, grading, upscaling, or second diffusion pass.")
    manifest_path=a.out/"triplet_manifest.json"
    write_json(manifest_path,manifest)
    progress_status(a.out,"loading")
    pipe=prepare_model(a)
    # Encode all prompts and reject CLIP truncation before launching the batch.
    encodings={}
    for ref in TRIPLET:
        for prompt in ref["positive_phases"].values():
            if prompt not in encodings:
                plain,pos,neg=encode_static(pipe,dict(prompt=prompt,negative=ref["negative"]))
                encodings[prompt]=(pos,neg)
                print("VALIDATED PROMPT:",plain,flush=True)
    def embeddings(ref):
        prompts=list(ref["positive_phases"].values())
        return [encodings[p][0] for p in prompts],encodings[prompts[0]][1]
    progress_status(a.out,"preflight")
    for ref in TRIPLET:
        pos,neg=embeddings(ref)
        # 16-frame probe checks native resolution; 20-frame probe for fusion
        # also exercises overlapping windows.
        probe_frames=20 if ref["weighted_temporal_fusion"] else WINDOW
        probe,_,_=render_pass(pipe,ref,pos,neg,probe_frames,1,lambda i,n:None,weight_schedule=reference_weights)
        del probe
        gc.collect();torch.cuda.empty_cache()
        print("PREFLIGHT PASS:",ref["name"],flush=True)
    failures=0
    for index,ref in enumerate(TRIPLET,1):
        out=a.out/ref["name"]
        out.mkdir(exist_ok=True)
        expected=planned_calls(FRAMES,STEPS,ref["overlap"])
        row=dict(ref,planned_unet_calls=expected,
            dynamic_schedule=schedule if ref["dynamic_conditioning"] else None,
            fusion_weights=list(FUSION_WEIGHTS) if ref["weighted_temporal_fusion"] else None)
        write_json(out/"run_manifest.json",row)
        started=time.monotonic()
        latent=None
        print(f"TEST {index}/3: {ref['name']} | {expected} UNet calls",flush=True)
        def report(i,n):
            elapsed=time.monotonic()-started
            print(f"{ref['name']} | DENOISE {i}/{n} | {elapsed/60:.1f} min",flush=True)
            progress_status(out,"denoising",step=i,total=n,info={"elapsed_seconds":elapsed})
            progress_status(a.out,"denoising",step=i,total=n,info={"clip":index,"clips":3})
        try:
            torch.cuda.reset_peak_memory_stats()
            progress_status(out,"denoising",step=0,total=STEPS)
            pos,neg=embeddings(ref)
            latent,count,history=render_pass(pipe,ref,pos,neg,FRAMES,STEPS,report,weight_schedule=reference_weights)
            seconds=time.monotonic()-started
            peak=torch.cuda.max_memory_allocated()/2**30
            torch.save(latent.cpu(),out/"completed_latents.pt")
            destination=out/ref["filename"]
            progress_status(out,"encoding",step=0,total=FRAMES)
            decode_to_mp4(pipe,latent,destination,FPS,lambda i,n:progress_status(out,"encoding",step=i,total=n))
            row.update(video=str(destination),latent_denoising_seconds=seconds,total_seconds=time.monotonic()-started,
                peak_allocated_gib=peak,unet_forward_calls=count,actual_conditioning_weights=history,status="complete")
            write_json(out/"completed_results.json",row)
            progress_status(out,"complete",step=FRAMES,total=FRAMES,info={"video":str(destination)})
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
        write_json(manifest_path,manifest)
    progress_status(a.out,"complete" if not failures else "completed_with_errors",step=3,total=3,info={"failures":failures})
    if failures:
        raise SystemExit(f"{failures} test(s) failed. See triplet_manifest.json.")
    print("ALL THREE REFERENCE TESTS COMPLETE:",a.out,flush=True)

if __name__=="__main__":
    main()
