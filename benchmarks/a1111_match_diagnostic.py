#!/usr/bin/env python3
"""A1111-compatible sampler/noise/CLIP diagnostic. Diffusers UNet and VAE retained."""
from __future__ import annotations
import argparse
import gc
import math
import time
import shutil
from pathlib import Path
from animatediff_long_context import SlidingContextController
from reference_match_triplet import encode_static,emphasis_parts,write_json,WIDTH,HEIGHT,FPS,WINDOW,STRIDE,LOOP
from stability_200_triplet import render_pass,planned_calls
from favourite_300_triplet import configuration_report

# Exact Sidetrack MP4 comment metadata, excluding the inactive LoRA tag.
PROMPT="strange looking people, cars driving,( High angle view of people walking around new york city, cctv:1.2),  shattering, ripping apart, destruction, leaves, plants growing, tearing"
NEGATIVE="nsfw, naked, duplicates, zoom, pan"
SEED,CFG,OVERLAP,FRAMES,STEPS=114,5.,4,100,20

def preset(name,kdiff=False,frame_noise=False,native_emphasis=False):
    return dict(name=name,source="sidetrack(2).mp4",original_lora_tag="shatterAnimatediff_v10:0.65",original_size=[720,1280],prompt=PROMPT,negative=NEGATIVE,
        seed=SEED,guidance=CFG,overlap=OVERLAP,frames=FRAMES,steps=STEPS,width=WIDTH,height=HEIGHT,
        fps=FPS,context=WINDOW,stride=STRIDE,loop=LOOP,dynamic_conditioning=False,
        weighted_temporal_fusion=False,kdiff=kdiff,frame_noise=frame_noise,native_emphasis=native_emphasis,
        lora=False,regional_masks=False,prompt_travel=False,
        filename=f"RTNVE_{name}_{FRAMES}f_{WIDTH}x{HEIGHT}_loopRP_cfg{CFG:g}_seed{SEED}.mp4")

QUAD=(preset("23A_baseline"),preset("23B_kdiff_sampler",True),
      preset("23C_kdiff_plus_noise",True,True),preset("23D_kdiff_noise_weighted",True,True,True))

def native_encode(pipe,ref):
    """A1111 Original emphasis: native dtype multiply and mean restoration,
    explicit EOS padding, final CLIP layer (skip 1). One chunk only."""
    import torch
    tok=pipe.tokenizer
    device=next(pipe.unet.parameters()).device
    def encode(text):
        parts=emphasis_parts(text)
        ids=[]; weights=[]
        for part,w in parts:
            tokens=tok(part,add_special_tokens=False,truncation=False)["input_ids"]
            ids.extend(tokens);weights.extend([w]*len(tokens))
        if ids!=tok("".join(p for p,w in parts),add_special_tokens=False,truncation=False)["input_ids"]:
            raise RuntimeError("CLIP token boundary mismatch")
        length=tok.model_max_length
        if len(ids)>length-2:
            raise RuntimeError("Prompt exceeds single CLIP chunk")
        pad=length-len(ids)-1
        ids=[tok.bos_token_id]+ids+[tok.eos_token_id]*pad
        weights=[1.]+weights+[1.]*pad
        with torch.inference_mode():
            z=pipe.text_encoder(torch.tensor([ids],device=device),return_dict=True).last_hidden_state
            w=torch.tensor([weights],device=device,dtype=z.dtype).unsqueeze(-1)
            m=z.mean()
            weighted=z*w
            if abs(float(weighted.mean()))<1e-8:
                raise RuntimeError("Invalid native emphasis normalization")
            result=weighted*(m/weighted.mean())
            if not bool(torch.isfinite(result).all()):
                raise RuntimeError("Invalid CLIP output")
            return result
    return encode(ref["prompt"]),encode(ref["negative"])

def noise_tensor(frames,seed,device,dtype,per_frame):
    import torch
    if not per_frame:
        return torch.randn((1,4,frames,HEIGHT//8,WIDTH//8),
            generator=torch.Generator(device=device).manual_seed(seed),device=device,dtype=dtype)
    # A1111 ImageRNG draws individual image latents with consecutive seeds.
    # Historical extension specifics may vary; this is a controlled approximation.
    samples=[torch.randn((4,HEIGHT//8,WIDTH//8),device=device,dtype=torch.float32,
        generator=torch.Generator(device=device).manual_seed(seed+i)) for i in range(frames)]
    return torch.stack(samples,dim=1).unsqueeze(0).to(dtype)

def sigma_schedule(alphas,steps):
    import torch
    train=((1-alphas)/alphas).sqrt().float().cpu()
    if not bool(torch.isfinite(train).all()) or not bool((train[1:]>train[:-1]).all()):
        raise RuntimeError("Invalid training sigma schedule")
    sigmas=torch.linspace(math.log(float(train[-1])),math.log(float(train[0])),steps).exp()
    return train,torch.cat([sigmas,torch.zeros(1)])

def sigma_to_t(sigma,train):
    import torch
    log_train=train.log()
    v=torch.tensor(math.log(float(sigma)),dtype=log_train.dtype)
    hi=int(torch.searchsorted(log_train,v).clamp(1,len(train)-1))
    lo=hi-1
    return lo+float(((v-log_train[lo])/(log_train[hi]-log_train[lo])).clamp(0,1))

def midpoint_update(x,denoised,previous,sigma,next_sigma,h_last,noise):
    """DPM++ 2M SDE midpoint, eta=1 and s_noise=1.
    Reference: k-diffusion sampling.py sample_dpmpp_2m_sde (MIT).
    """
    if next_sigma==0:
        return denoised,None
    h=math.log(sigma/next_sigma)
    coeff=-math.expm1(-2*h)
    result=(next_sigma/sigma)*math.exp(-h)*x+coeff*denoised
    if previous is not None:
        result=result+0.5*coeff*(h/h_last)*(denoised-previous)
    result=result+noise*next_sigma*math.sqrt(coeff)
    return result,h

def kdiff_pass(pipe,ref,pos,neg,frames,steps,report):
    import torch
    import torchsde
    device=pos.device;dtype=pos.dtype
    if pipe.scheduler.config.prediction_type!="epsilon":
        raise RuntimeError("Diagnostic expects SD1.5 epsilon prediction")
    train,sigmas=sigma_schedule(pipe.scheduler.alphas_cumprod.float(),steps)
    conditioning=torch.cat([neg.repeat(frames,1,1),pos.repeat(frames,1,1)]).contiguous()
    control=SlidingContextController(pipe.unet,frames,WINDOW,ref["overlap"],STRIDE,LOOP,
                                     frame_conditioning=conditioning)
    with torch.inference_mode():
        x=noise_tensor(frames,ref["seed"],device,dtype,ref["frame_noise"]).float()*float(sigmas[0])
        # Brownian bridge on sigma (not log sigma), seeded deterministically.
        # Tree state on CPU to avoid increasing peak GPU allocation.
        tree=None
        if steps>1:
            tree=torchsde.BrownianTree(float(sigmas[-2]),torch.zeros(x.shape,dtype=torch.float32),
                                     float(sigmas[0]),entropy=ref["seed"])
        previous=None;h_last=None
        for i in range(steps):
            s,s_next=float(sigmas[i]),float(sigmas[i+1])
            # k-diffusion DiscreteEpsDDPMDenoiser: input preconditioning,
            # log-sigma timestep interpolation, CFG, conversion to x0.
            t=torch.tensor(sigma_to_t(s,train),device=device,dtype=torch.float32)
            scaled=(x/math.sqrt(1+s*s)).to(dtype)
            model_input=torch.cat([scaled,scaled],dim=0)
            prediction=control.forward(model_input,t,encoder_hidden_states=conditioning).sample.float()
            uncond,cond=prediction.chunk(2,dim=0)
            denoised=x-s*(uncond+ref["guidance"]*(cond-uncond))
            del prediction,uncond,cond,model_input,scaled
            if s_next:
                noise=tree(s_next,s).to(device=device)/math.sqrt(s-s_next)
                # BrownianTree wrapper uses signed descending increments.
                noise=-noise
            else:
                noise=None
            x,h_last=midpoint_update(x,denoised,previous,s,s_next,h_last,noise)
            previous=denoised
            del noise
            if not bool(torch.isfinite(x).all()):
                raise RuntimeError(f"Non-finite latent at step {i+1}")
            report(i+1,steps)
        torch.cuda.synchronize()
        if control.total_unet_calls!=planned_calls(frames,steps,ref["overlap"]):
            raise RuntimeError("Temporal schedule mismatch")
        return x.to(dtype),control.total_unet_calls,[float(s) for s in sigmas]

def main():
    import torch
    import diffusers
    import torchsde
    from animatediff_v3 import prepare_model
    from overnight_1000 import progress_status,decode_to_mp4
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--motion",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("benchmarks/results/a1111_match_sidetrack_100f_quad"))
    a=p.parse_args()
    for path in (a.checkpoint,a.motion):
        if not path.is_file(): raise FileNotFoundError(path)
    a.out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.out).free<2*1024**3: raise RuntimeError("At least 2 GiB free disk required")
    a.width,a.height,a.fps,a.vae_slicing=WIDTH,HEIGHT,FPS,True
    manifest=dict(tests=list(QUAD),results=[],checkpoint=str(a.checkpoint),motion=str(a.motion),
        torch=torch.__version__,diffusers=diffusers.__version__,torchsde=getattr(torchsde,"__version__","unknown"),
        notes="Controlled incremental changes. B implements k-diffusion midpoint equations with CPU float32 Brownian tree; C uses consecutive per-frame float32 GPU seeds; D additionally uses native dtype CLIP emphasis and EOS padding. Not exact historical A1111 reproduction; same Diffusers motion model and VAE throughout.")
    file=a.out/"quad_manifest.json"
    write_json(file,manifest)
    progress_status(a.out,"loading")
    pipe=prepare_model(a)
    write_json(a.out/"pipeline_diagnostic.json",configuration_report(pipe,a))
    _,pos,neg=encode_static(pipe,QUAD[0])
    native_pos,native_neg=native_encode(pipe,QUAD[-1])
    def run(ref,frames,steps,report):
        p,n=(native_pos,native_neg) if ref["native_emphasis"] else (pos,neg)
        if ref["kdiff"]:
            return kdiff_pass(pipe,ref,p,n,frames,steps,report)
        latent,calls,_=render_pass(pipe,ref,[p,p,p],n,frames,steps,report)
        return latent,calls,None
    progress_status(a.out,"preflight")
    # Two denoising steps exercise stochastic update and final x0 conversion.
    for ref in QUAD:
        probe,_,_=run(ref,WINDOW,2,lambda i,n:None)
        del probe
        gc.collect();torch.cuda.empty_cache()
        print("PREFLIGHT PASS:",ref["name"],flush=True)
    failures=0
    for i,ref in enumerate(QUAD,1):
        out=a.out/ref["name"];out.mkdir(exist_ok=True)
        row=dict(ref,planned_unet_calls=planned_calls(FRAMES,STEPS,ref["overlap"]))
        write_json(out/"run_manifest.json",row)
        start=time.monotonic();latent=None
        def report(step,total):
            elapsed=time.monotonic()-start
            print(f"{ref['name']} | {step}/{total} | {elapsed/60:.1f} min",flush=True)
            progress_status(out,"denoising",step=step,total=total,info={"elapsed_seconds":elapsed})
            progress_status(a.out,"denoising",step=step,total=total,info={"clip":i,"clips":4})
        try:
            torch.cuda.reset_peak_memory_stats()
            progress_status(out,"denoising",step=0,total=STEPS)
            latent,calls,sigmas=run(ref,FRAMES,STEPS,report)
            seconds=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()/2**30
            torch.save(latent.cpu(),out/"completed_latents.pt")
            destination=out/ref["filename"]
            progress_status(out,"encoding",step=0,total=FRAMES)
            decode_to_mp4(pipe,latent,destination,FPS,lambda j,n:progress_status(out,"encoding",step=j,total=n))
            row.update(video=str(destination),latent_denoising_seconds=seconds,
                total_seconds=time.monotonic()-start,peak_allocated_gib=peak,unet_forward_calls=calls,
                sigmas=sigmas,status="complete")
            write_json(out/"completed_results.json",row)
            progress_status(out,"complete",step=FRAMES,total=FRAMES,info={"video":str(destination)})
            print("COMPLETE:",destination,flush=True)
        except Exception as exc:
            failures+=1;row.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            write_json(out/"failed_results.json",row);progress_status(out,"failed",info={"error":row["error"]})
            print("FAILED:",row["error"],flush=True)
        finally:
            del latent
            gc.collect();torch.cuda.empty_cache()
        manifest["results"].append(row);write_json(file,manifest)
    progress_status(a.out,"complete" if not failures else "completed_with_errors",step=4,total=4,info={"failures":failures})
    if failures: raise SystemExit(f"{failures} tests failed; see quad_manifest.json")
    print("ALL FOUR TESTS COMPLETE:",a.out,flush=True)

if __name__=="__main__":
    main()
