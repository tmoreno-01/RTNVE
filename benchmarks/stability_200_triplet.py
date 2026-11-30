#!/usr/bin/env python3
"""Three controlled 200-frame stability experiments using the existing V3 engine."""
from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path

from animatediff_long_context import SlidingContextController, uniform_contexts, frame_condition_indices
from reference_match_triplet import encode_static, write_json, LOOP, WIDTH, HEIGHT, FPS, WINDOW, STRIDE

FRAMES, STEPS, CFG, SEED, OVERLAP = 200, 20, 5.0, 1223, 4
# Compact, explicitly weighted text fits a single SD1.5 CLIP context.
ANCHOR = "(recognisable people, faces, cars and buses:1.25), (high angle CCTV view of New York streets:1.2), crowds, deep focus, detailed architecture, documentary realism"
BALANCED = "(recognisable people, faces, cars and buses:1.25), (high angle CCTV view of New York streets:1.2), crowds, deep focus, detailed buildings, shattering, ripping apart, tearing, vines"
SURREAL = "strange looking people, faces, cars, buses, motorbikes, (high angle CCTV view of New York streets:1.2), shattering, ripping apart, tearing, vines, surreal transformations, recognisable subjects"
NEGATIVE = "nsfw, naked, duplicates, zoom, pan, abstract blobs, meaningless shapes, large flat colour areas, smooth gradients, empty sky, blank areas, malformed vehicles, melted faces, isolated subject"
# Anchor, balanced and surreal embedding mixtures over denoising steps.
# Maintain an explicit anchor contribution even at the final step.
KEYS = ((0,.80,.20,0.),(6,.65,.35,0.),(10,.30,.60,.10),
        (13,.20,.55,.25),(19,.20,.20,.60))
FUSION_WEIGHTS = (.15,.25,.40,.60,.80,.95,1.,1.,1.,1.,.95,.80,.60,.40,.25,.15)

def phase_weights(step):
    if not 0 <= step < STEPS:
        raise ValueError("Denoising step outside schedule")
    for left,right in zip(KEYS,KEYS[1:]):
        if left[0] <= step <= right[0]:
            t=(step-left[0])/(right[0]-left[0])
            return tuple(a+(b-a)*t for a,b in zip(left[1:],right[1:]))
    raise RuntimeError("Uncovered conditioning step")

def preset(name, dynamic=False, fusion=False):
    return dict(name=name, source="highercar.mp4", frames=FRAMES, steps=STEPS,
                guidance=CFG, seed=SEED, width=WIDTH, height=HEIGHT, fps=FPS,
                loop=LOOP, context=WINDOW, overlap=OVERLAP, stride=STRIDE,
                prompt=BALANCED, negative=NEGATIVE, dynamic_conditioning=dynamic,
                weighted_temporal_fusion=fusion, lora=False, regional_masks=False,
                prompt_travel=False,
                filename=f"RTNVE_{name}_200f_1280x720_loopRP_cfg5_seed1223.mp4")

TRIPLET = (
    preset("19A_semantic_anchor"),
    preset("19B_dynamic_conditioning", True),
    preset("19C_dynamic_plus_weighted_fusion", True, True),
)

def planned_calls(frames=FRAMES,steps=STEPS,overlap=OVERLAP):
    return sum(len(uniform_contexts(s,frames,WINDOW,STRIDE,overlap,LOOP))
               for s in range(steps))

class StabilityController(SlidingContextController):
    """A/B retain the original overwrite rule; C blends overlapping UNet
    predictions in float32. All modes use the original R-P schedule.
    Conditioning changes by denoising step, not by video frame.
    """
    def __init__(self,unet,frames,positive,negative,dynamic=False,fusion=False,*,overlap=OVERLAP,weight_schedule=phase_weights):
        super().__init__(unet,frames,WINDOW,overlap,STRIDE,LOOP)
        self.weight_schedule=weight_schedule
        self.positive=positive
        self.negative=negative
        self.dynamic=dynamic
        self.fusion=fusion
        self.fixed_negative=negative.repeat(frames,1,1)
        self.history=[]

    def forward(self,sample,timestep,*args,**kwargs):
        import torch
        if sample.ndim!=5 or sample.shape[0]!=2 or sample.shape[2]!=self.frames:
            raise RuntimeError(f"Expected two CFG streams with {self.frames} frames; got {tuple(sample.shape)}")
        if args:
            raise RuntimeError("Unexpected positional UNet conditioning")
        weights=self.weight_schedule(self.step) if self.dynamic else (0.,1.,0.)
        self.history.append(weights)
        if self.dynamic:
            pos=sum(w*e.float() for w,e in zip(weights,self.positive)).to(self.positive[0].dtype)
        else:
            pos=self.positive[1]
        self.frame_conditioning=torch.cat([self.fixed_negative,pos.repeat(self.frames,1,1)]).contiguous()
        if not self.fusion:
            return super().forward(sample,timestep,**kwargs)

        windows=uniform_contexts(self.step,self.frames,self.window,self.stride,self.overlap,self.loop)
        accumulator=torch.zeros_like(sample,dtype=torch.float32)
        normalizer=torch.zeros(self.frames,device=sample.device,dtype=torch.float32)
        weights_tensor=torch.tensor(FUSION_WEIGHTS,device=sample.device,dtype=torch.float32)
        broadcast=weights_tensor.view(1,1,self.window,1,1)
        last_output=None
        for indices in windows:
            idx=torch.tensor(indices,device=sample.device,dtype=torch.long)
            small=sample.index_select(2,idx)
            cond_indices=torch.tensor(frame_condition_indices(sample.shape[0],self.frames,indices),
                                      device=self.frame_conditioning.device,dtype=torch.long)
            small_kwargs=kwargs.copy()
            small_kwargs["encoder_hidden_states"]=self.frame_conditioning.index_select(0,cond_indices)
            result=self.original_forward(small,timestep,**small_kwargs)
            if not hasattr(result,"sample") or result.sample.shape!=small.shape:
                raise RuntimeError("Unexpected weighted-window UNet output")
            accumulator.index_add_(2,idx,result.sample.float()*broadcast)
            normalizer.index_add_(0,idx,weights_tensor)
            last_output=result
            self.total_unet_calls+=1
        if not bool((normalizer>0).all()):
            raise RuntimeError("Weighted fusion left uncovered frames")
        accumulator.div_(normalizer.view(1,1,self.frames,1,1))
        self.step+=1
        if self.step==1:
            print(f"Weighted temporal fusion: {len(windows)} windows; {self.frames} frames covered.",flush=True)
        return last_output.__class__(sample=accumulator.to(sample.dtype))

def render_pass(pipe,ref,positive,negative,frames,steps,report,*,weight_schedule=phase_weights):
    import torch
    width,height=ref.get("width",WIDTH),ref.get("height",HEIGHT)
    pipe.scheduler=type(pipe.scheduler).from_config(pipe.scheduler.config)
    original=pipe.unet.forward
    controller=StabilityController(pipe.unet,frames,positive,negative,
                                   ref["dynamic_conditioning"],ref["weighted_temporal_fusion"],
                                   overlap=ref["overlap"],weight_schedule=weight_schedule)
    def callback(pipeline,step,timestep,kwargs):
        report(step+1,steps)
        return kwargs
    try:
        pipe.unet.forward=controller.forward
        with torch.inference_mode():
            output=pipe(prompt_embeds=positive[1],negative_prompt_embeds=negative,
                        num_frames=frames,width=width,height=height,
                        num_inference_steps=steps,guidance_scale=ref["guidance"],
                        generator=torch.Generator("cuda").manual_seed(ref["seed"]),output_type="latent",
                        callback_on_step_end=callback,callback_on_step_end_tensor_inputs=["latents"])
            latent=output.frames
            if tuple(latent.shape)!=(1,4,frames,height//8,width//8):
                raise RuntimeError(f"Unexpected latent dimensions: {tuple(latent.shape)}")
            if not bool(torch.isfinite(latent).all()):
                raise RuntimeError("Non-finite latents")
        torch.cuda.synchronize()
        if controller.total_unet_calls!=planned_calls(frames,steps,ref["overlap"]) or controller.step!=steps:
            raise RuntimeError("Denoising schedule mismatch")
        return latent.detach(),controller.total_unet_calls,controller.history
    finally:
        pipe.unet.forward=original
        controller.frame_conditioning=None

def main():
    import torch
    import diffusers
    from animatediff_v3 import prepare_model
    from overnight_1000 import progress_status, decode_to_mp4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--motion",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("benchmarks/results/stability_200f_triplet"))
    a=p.parse_args()
    for path in (a.checkpoint,a.motion):
        if not path.is_file():
            raise FileNotFoundError(path)
    a.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.out).free<2*1024**3:
        raise RuntimeError("At least 2 GiB free disk required")
    a.width,a.height,a.fps,a.vae_slicing=WIDTH,HEIGHT,FPS,True
    phases=dict(anchor=ANCHOR,balanced=BALANCED,surreal=SURREAL)
    schedule=[list(phase_weights(i)) for i in range(STEPS)]
    manifest=dict(tests=list(TRIPLET),results=[],checkpoint=str(a.checkpoint),motion=str(a.motion),
                  torch=torch.__version__,diffusers=diffusers.__version__,
                  positive_phases=phases,dynamic_schedule=schedule,
                  phase_order=["anchor","balanced","surreal"],fusion_weights=list(FUSION_WEIGHTS),
                  notes="A static weighted prompt; B dynamic CLIP embedding blend; C same B plus centre-weighted temporal prediction fusion. Native single-pass 720p.")
    file=a.out/"triplet_manifest.json"
    write_json(file,manifest)
    progress_status(a.out,"loading")
    pipe=prepare_model(a)
    positive=[]
    negative=None
    for name,prompt in phases.items():
        plain,pos,neg=encode_static(pipe,dict(prompt=prompt,negative=NEGATIVE))
        print(f"{name.upper()} PROMPT: {plain}",flush=True)
        positive.append(pos)
        if negative is None:
            negative=neg
    del pos,neg
    print("All three positive prompts and shared negative passed CLIP validation.",flush=True)
    expected=planned_calls()
    print(f"Each full test: {expected} UNet calls",flush=True)
    # Exercise all three modes before starting expensive full-length renders.
    progress_status(a.out,"preflight")
    for ref in TRIPLET:
        probe,_,_=render_pass(pipe,ref,positive,negative,WINDOW,1,lambda i,n:None)
        del probe
        gc.collect();torch.cuda.empty_cache()
        print("PREFLIGHT PASS:",ref["name"],flush=True)

    failures=0
    for index,ref in enumerate(TRIPLET,1):
        out=a.out/ref["name"]
        out.mkdir(exist_ok=True)
        row=dict(ref,planned_unet_calls=expected,positive_phases=phases,
                 dynamic_schedule=schedule if ref["dynamic_conditioning"] else None,
                 fusion_weights=list(FUSION_WEIGHTS) if ref["weighted_temporal_fusion"] else None)
        write_json(out/"run_manifest.json",row)
        started=time.monotonic()
        latent=None
        print(f"\\nTEST {index}/3: {ref['name']}",flush=True)
        def report(i,n):
            elapsed=time.monotonic()-started
            print(f"{ref['name']} | DENOISE {i}/{n} | {elapsed/60:.1f} min",flush=True)
            progress_status(out,"denoising",step=i,total=n,info={"elapsed_seconds":elapsed})
            progress_status(a.out,"denoising",step=i,total=n,info={"clip":index,"clips":3})
        try:
            torch.cuda.reset_peak_memory_stats()
            progress_status(out,"denoising",step=0,total=STEPS)
            latent,count,history=render_pass(pipe,ref,positive,negative,FRAMES,STEPS,report)
            seconds=time.monotonic()-started
            peak=torch.cuda.max_memory_allocated()/2**30
            torch.save(latent.cpu(),out/"completed_latents.pt")
            destination=out/ref["filename"]
            progress_status(out,"encoding",step=0,total=FRAMES)
            decode_to_mp4(pipe,latent,destination,FPS,
                          lambda i,n:progress_status(out,"encoding",step=i,total=n))
            row.update(video=str(destination),latent_denoising_seconds=seconds,
                       total_seconds=time.monotonic()-started,peak_allocated_gib=peak,
                       unet_forward_calls=count,actual_conditioning_weights=history,status="complete")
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
        write_json(file,manifest)
    progress_status(a.out,"complete" if not failures else "completed_with_errors",step=3,total=3,info={"failures":failures})
    if failures:
        raise SystemExit(f"{failures} test(s) failed. See triplet_manifest.json.")
    print("ALL THREE STABILITY TESTS COMPLETE:",a.out,flush=True)

if __name__=="__main__":
    main()
