#!/usr/bin/env python3
"""Sidetrack boundary diagnostic, same original prompt and baseline sampler."""
from __future__ import annotations
import argparse
import gc
import random
import shutil
import time
from pathlib import Path
from animatediff_long_context import SlidingContextController,uniform_contexts,frame_condition_indices
from reference_match_triplet import encode_static,write_json,WIDTH,HEIGHT,FPS,WINDOW,STRIDE,LOOP
from favourite_300_triplet import configuration_report,SIDETRACK,NEGATIVE

FRAMES,STEPS,SEED,CFG=100,20,114,5.
WEIGHTS=(.15,.25,.40,.60,.80,.95,1.,1.,1.,1.,.95,.80,.60,.40,.25,.15)

def preset(name,irregular=False,overlap=8):
    return dict(name=name,source="sidetrack(2).mp4",prompt=SIDETRACK,
        negative=NEGATIVE,seed=SEED,frames=FRAMES,width=WIDTH,height=HEIGHT,
        fps=FPS,steps=STEPS,guidance=CFG,context=WINDOW,overlap=overlap,stride=STRIDE,
        loop=LOOP,irregular=irregular,weighted_temporal_fusion=True,
        dynamic_conditioning=False,regional_masks=False,prompt_travel=False,lora=False,
        filename=f"RTNVE_{name}_100f_1280x720_loopRP_cfg5_seed114.mp4")

TESTS=(preset("24A_dense_overlap"),preset("24B_irregular_context",True))
REGULAR_TESTS=(preset("24D_original_overlap",overlap=4),TESTS[0])
LINEAR_TESTS=(dict(preset("25B_linear_beta_dense_overlap"),beta_schedule="linear",beta_start=0.00085,beta_end=0.012,num_train_timesteps=1000),)
# Preserve both successful test-25 paths; change only dimensions and seed.
HIGH_RES_TESTS=(dict(LINEAR_TESTS[0],name="26B_linear_beta_dense_overlap",
    width=1536,height=864,seed=1889,
    filename="RTNVE_26B_linear_beta_dense_overlap_100f_1536x864_loopRP_cfg5_seed1889.mp4"),)

# Production pairs share prompt, negative conditioning, seed and length across engines.
FINAL_PROMPTS=(
    ("sidetrack",SIDETRACK,NEGATIVE,114),
    ("city_reflections","people walking, blurred faces and smeared body parts, television screens, computer monitors, information displays, taxis and cars driving, crowded traffic, (medium angle view of people walking around new york city, cctv:1.4), shattering, ripping apart, broken glass, torn paper, dark reflections, dense foreground and background","nsfw",731),
    ("underground","medium angle view of lots of faces all squeezed together in an underground train station, men and women in different outfits, blurred facial features, smeared body parts, crowded commuters, information screens, reflections, shattering, breaking apart in pieces, torn paper, glass fragments, dense background and foreground","nsfw",1223),
)

def final_preset(pair,engine):
    if pair not in (1,2,3) or engine not in ("A1111","RTNVE"):
        raise ValueError("Invalid final pair or engine")
    theme,prompt,negative,seed=FINAL_PROMPTS[pair-1]
    name=f"FINAL_{pair:02d}_{engine}"
    return dict(LINEAR_TESTS[0],name=name,source=theme,engine=engine,
        prompt=prompt,negative=negative,seed=seed,frames=300,
        filename=f"{name}_seed{seed}_300f_1280x720.mp4")

def latent_shape(ref,frames):
    return (1,4,frames,ref["height"]//8,ref["width"]//8)


def schedule_report(scheduler):
    import torch
    a=scheduler.alphas_cumprod.detach().double().cpu()
    return dict(beta_schedule=scheduler.config.beta_schedule,beta_start=scheduler.config.beta_start,
        beta_end=scheduler.config.beta_end,num_train_timesteps=len(a),
        alpha_first=float(a[0]),alpha_last=float(a[-1]),sigma_max=float(torch.sqrt((1-a[-1])/a[-1])))


def apply_linear_schedule(pipe):
    import torch
    # A1111 AnimateDiff SD1.5 _set_ddim_alpha uses a linear beta ramp.
    before=schedule_report(pipe.scheduler)
    pipe.scheduler=type(pipe.scheduler).from_config(pipe.scheduler.config,
        beta_schedule="linear",beta_start=0.00085,beta_end=0.012,
        num_train_timesteps=1000,trained_betas=None,rescale_betas_zero_snr=False)
    expected=torch.cumprod(1-torch.linspace(0.00085,0.012,1000,dtype=torch.float32),dim=0)
    if not torch.allclose(pipe.scheduler.alphas_cumprod.cpu(),expected,rtol=2e-6,atol=1e-8):
        raise RuntimeError("Scheduler does not reproduce the AnimateDiff linear alpha schedule")
    after=schedule_report(pipe.scheduler)
    print("BASELINE SCHEDULE:",before,flush=True)
    print("ANIMATEDIFF LINEAR SCHEDULE:",after,flush=True)
    return dict(before=before,after=after)


def windows_for(step,frames,irregular,overlap=8):
    if not irregular or frames<=WINDOW:
        return uniform_contexts(step,frames,WINDOW,STRIDE,overlap,LOOP)
    # Variable deterministic hops, bounded between six and ten frames for
    # these 100-frame renders, with a new cyclic origin on each denoise step.
    rng=random.Random(91817+step)
    count=(frames+7)//8
    gaps=[6]*count
    left=frames-sum(gaps)
    if left<0: raise ValueError("Too few frames for variable-hop schedule")
    while left:
        candidates=[i for i,g in enumerate(gaps) if g<10]
        if not candidates: raise RuntimeError("Cannot construct variable-hop coverage")
        gaps[rng.choice(candidates)]+=1
        left-=1
    rng.shuffle(gaps)
    offset=rng.randrange(frames)
    windows=[]
    for gap in gaps:
        windows.append([(offset+i)%frames for i in range(WINDOW)])
        offset+=gap
    if set(i for w in windows for i in w)!=set(range(frames)):
        raise RuntimeError("Incomplete variable-hop coverage")
    return windows

def planned_calls(frames,steps,irregular,overlap=8):
    return sum(len(windows_for(s,frames,irregular,overlap)) for s in range(steps))

class TemporalController(SlidingContextController):
    def __init__(self,unet,frames,irregular,overlap=8):
        super().__init__(unet,frames,WINDOW,overlap,STRIDE,LOOP)
        self.irregular=irregular
    def forward(self,sample,timestep,*args,**kwargs):
        import torch
        if args or sample.ndim!=5 or sample.shape[2]!=self.frames:
            raise RuntimeError("Unexpected UNet arguments")
        embeddings=kwargs["encoder_hidden_states"]
        if embeddings.shape[0]!=sample.shape[0]*self.frames:
            raise RuntimeError("Unexpected CFG conditioning shape")
        windows=windows_for(self.step,self.frames,self.irregular,self.overlap)
        acc=torch.zeros_like(sample,dtype=torch.float32)
        norm=torch.zeros(self.frames,device=sample.device,dtype=torch.float32)
        weights=torch.tensor(WEIGHTS,device=sample.device,dtype=torch.float32)
        broadcast=weights.view(1,1,WINDOW,1,1)
        for indices in windows:
            idx=torch.tensor(indices,device=sample.device,dtype=torch.long)
            small=sample.index_select(2,idx)
            ci=torch.tensor(frame_condition_indices(sample.shape[0],self.frames,indices),
                device=embeddings.device,dtype=torch.long)
            kw=kwargs.copy()
            kw["encoder_hidden_states"]=embeddings.index_select(0,ci)
            result=self.original_forward(small,timestep,**kw)
            if result.sample.shape!=small.shape: raise RuntimeError("Invalid context output")
            acc.index_add_(2,idx,result.sample.float()*broadcast)
            norm.index_add_(0,idx,weights)
            self.total_unet_calls+=1
        if not bool((norm>0).all()): raise RuntimeError("Uncovered context")
        acc.div_(norm.view(1,1,self.frames,1,1))
        self.step+=1
        return result.__class__(sample=acc.to(sample.dtype))

def render_pass(pipe,ref,positive,negative,frames,steps,report):
    import torch
    pipe.scheduler=type(pipe.scheduler).from_config(pipe.scheduler.config)
    orig=pipe.unet.forward
    control=TemporalController(pipe.unet,frames,ref["irregular"],ref["overlap"])
    def callback(pipeline,step,timestep,kwargs):
        report(step+1,steps)
        return kwargs
    try:
        pipe.unet.forward=control.forward
        with torch.inference_mode():
            out=pipe(prompt_embeds=positive[1],negative_prompt_embeds=negative,
                num_frames=frames,width=ref["width"],height=ref["height"],num_inference_steps=steps,
                guidance_scale=ref["guidance"],generator=torch.Generator("cuda").manual_seed(ref["seed"]),
                output_type="latent",callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=["latents"])
            latent=out.frames
            if tuple(latent.shape)!=latent_shape(ref,frames) or not bool(torch.isfinite(latent).all()):
                raise RuntimeError("Invalid output latents")
        torch.cuda.synchronize()
        if control.step!=steps or control.total_unet_calls!=planned_calls(frames,steps,ref["irregular"],ref["overlap"]):
            raise RuntimeError("Context count mismatch")
        return latent.detach(),control.total_unet_calls,None
    finally:
        pipe.unet.forward=orig

def main():
    import torch
    import diffusers
    from animatediff_v3 import prepare_model
    from overnight_1000 import progress_status,decode_to_mp4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--motion",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--regular-only",action="store_true")
    p.add_argument("--linear-schedule",action="store_true",help="25B: hold 24A constant except the diffusion beta schedule")
    p.add_argument("--high-resolution",action="store_true",help="26B: corrected 25B at native 1536x864, seed1889")
    p.add_argument("--final-pair",type=int,choices=(1,2,3),help="Render one 300-frame production RTNVE pair member")
    a=p.parse_args()
    if a.final_pair is not None:
        if a.regular_only or a.high_resolution:
            p.error("--final-pair is a separate preset")
        a.linear_schedule=True
    if a.high_resolution and a.regular_only:
        p.error("--high-resolution cannot be combined with --regular-only")
    if a.high_resolution:
        a.linear_schedule=True
    refs=(final_preset(a.final_pair,"RTNVE"),) if a.final_pair else (HIGH_RES_TESTS if a.high_resolution else (LINEAR_TESTS if a.linear_schedule else (REGULAR_TESTS if a.regular_only else TESTS)))
    if a.out is None and a.final_pair:
        a.out=Path("benchmarks/results/final_300f_pairs_720p")/f"pair_{a.final_pair:02d}"/"RTNVE"
    if a.out is None:
        a.out=Path("benchmarks/results/sidetrack_26_1536/26B" if a.high_resolution else ("benchmarks/results/sidetrack_25_linear" if a.linear_schedule else "benchmarks/results/sidetrack_temporal_100f"))
    for path in (a.checkpoint,a.motion):
        if not path.is_file():
            raise FileNotFoundError(path)
    a.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.out).free<2*1024**3:
        raise RuntimeError("At least 2 GiB free disk required")
    a.width,a.height,a.fps,a.vae_slicing=refs[0]["width"],refs[0]["height"],refs[0]["fps"],True
    manifest=dict(tests=list(refs),results=[],checkpoint=str(a.checkpoint),motion=str(a.motion),
        torch=torch.__version__,diffusers=diffusers.__version__,
        notes="Same Sidetrack prompt, seed, CFG and baseline RTNVE sampler as 23A. 24D holds original context16/overlap4 and changes only prediction aggregation to weighted normalization; 24A increases overlap to 8. Regular-only mode excludes variable hops. No image crossfades, grading or LoRA.")
    file=a.out/"triplet_manifest.json"
    write_json(file,manifest)
    progress_status(a.out,"loading")
    pipe=prepare_model(a)
    if a.linear_schedule:
        manifest["notes"]="25B isolates the SD1.5 AnimateDiff linear beta schedule against 24A. Same seed, 16/8 weighted fusion, sampler, prompt, dimensions and steps. No post-grade."
        if a.high_resolution:
            manifest["notes"]="26B preserves 25B corrected linear betas, weighted 16/8 context, original Sidetrack prompts, CFG5, 20 steps, R-P, 100 frames, 10fps. Native 1536x864 and shared seed1889 only. No resize or grading."
        if a.final_pair:
            manifest["notes"]="Production 300-frame render with the corrected 25B engine: native 1280x720, linear betas, weighted 16/8 context, CFG5, 20 steps, R-P, 10fps. Shared prompt and seed with A1111 pair. No post-grade or resizing."
        manifest["schedule_comparison"]=apply_linear_schedule(pipe)
        write_json(file,manifest)
        write_json(a.out/"schedule_comparison.json",manifest["schedule_comparison"])
    write_json(a.out/"pipeline_diagnostic.json",configuration_report(pipe,a))
    enc={}
    for ref in refs:
        if ref["prompt"] not in enc:
            plain,pos,neg=encode_static(pipe,ref)
            enc[ref["prompt"]]=([pos,pos,pos],neg)
            print("VALIDATED PROMPT:",plain,flush=True)
    progress_status(a.out,"preflight")
    for ref in refs:
        for step in range(ref["steps"]):
            coverage=windows_for(step,ref["frames"],ref["irregular"],ref["overlap"])
            if set(i for w in coverage for i in w)!=set(range(ref["frames"])):
                raise RuntimeError("Incomplete full-length context coverage")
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
        row=dict(ref,planned_unet_calls=planned_calls(n,ref["steps"],ref["irregular"],ref["overlap"]))
        if a.linear_schedule:
            row["schedule"]=schedule_report(pipe.scheduler)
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
            if a.final_pair:
                import imageio.v2 as iio
                with iio.get_reader(str(destination)) as reader:
                    meta=reader.get_meta_data()
                    if tuple(meta["size"])!=(ref["width"],ref["height"]) or reader.count_frames()!=n or abs(float(meta["fps"])-ref["fps"])>0.1:
                        raise RuntimeError("Final MP4 dimensions, frame count or FPS mismatch")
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
