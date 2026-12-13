import argparse,json,math,os,time,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM,AutoTokenizer,GPT2LMHeadModel

def encode(t,s):
 x=t.encode(s); return x.ids if hasattr(x,"ids") else list(x)
def eos(t): return t.token_to_id("<|endoftext|>") if isinstance(t,Tokenizer) else t.eos_token_id
def decode(t,x): return t.decode(x) if isinstance(t,Tokenizer) else t.decode(x,skip_special_tokens=True)
def docs(p):
 f=pd.read_parquet(p,columns=["text"]); return [x for x in f.text if isinstance(x,str) and x.strip()]
def blocks(ds,t,n,p):
 if p.exists(): return np.load(p,mmap_mode="r")
 p.parent.mkdir(parents=True,exist_ok=True); rows=[]; carry=[]; e=eos(t)
 for d in ds:
  carry.extend(encode(t,d))
  if e is not None: carry.append(e)
  while len(carry)>=n: rows.append(np.asarray(carry[:n],dtype=np.uint32)); del carry[:n]
 a=np.stack(rows); q=p.with_suffix(".tmp")
 with q.open("wb") as f: np.save(f,a,allow_pickle=False)
 os.replace(q,p); return np.load(p,mmap_mode="r")
def evaluate(m,b,bs,dev):
 m.eval(); z=n=0
 with torch.inference_mode():
  for i in range(0,len(b),bs):
   x=torch.as_tensor(np.asarray(b[i:i+bs],dtype=np.int64),device=dev)
   with torch.autocast("cuda",dtype=torch.bfloat16): l=m(input_ids=x,labels=x).loss
   z+=l.item()*len(x); n+=len(x)
 m.train(); return z/n
def generation(m,t,dev):
 out=[]
 for prompt in ["В тот вечер писатель вернулся домой и","Старый дом стоял на краю деревни, где"]:
  ids=torch.tensor([encode(t,prompt)],device=dev); modes={}
  for name,opt in [("greedy",{"do_sample":False}),("controlled",{"do_sample":True,"temperature":.8,"top_p":.9,"repetition_penalty":1.15,"no_repeat_ngram_size":3})]:
   with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
    x=m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=80,eos_token_id=eos(t),pad_token_id=eos(t),**opt)[0].tolist()
   g=[tuple(x[i:i+3]) for i in range(max(0,len(x)-2))]
   modes[name]={"text":decode(t,x),"distinct_trigram_ratio":len(set(g))/max(1,len(g)),"repeated_trigrams":len(g)-len(set(g))}
  out.append({"prompt":prompt,**modes})
 return out
def save_tok(t,p):
 if isinstance(t,Tokenizer): t.save(str(p/"tokenizer.json"))
 else: t.save_pretrained(p)
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,required=True); p.add_argument("--run-dir",type=Path,required=True)
 p.add_argument("--init-run",type=Path); p.add_argument("--model-id"); p.add_argument("--context",type=int,default=512)
 p.add_argument("--batch",type=int,default=8); p.add_argument("--epochs",type=int,default=3); p.add_argument("--lr",type=float,default=1e-4); a=p.parse_args()
 if bool(a.init_run)==bool(a.model_id): p.error("Specify exactly one init-run or model-id")
 if a.run_dir.exists(): raise FileExistsError(a.run_dir)
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError("CUDA BF16 required")
 a.run_dir.mkdir(parents=True); dev=torch.device("cuda"); torch.manual_seed(42); np.random.seed(42); random.seed(42)
 torch.set_num_threads(max(1,int(os.getenv("SLURM_CPUS_PER_TASK","8"))))
 data=a.data_dir.resolve(); tr,va,te=[docs(data/(x+".parquet")) for x in ["train","validation","test"]]; optstate=None
 if a.init_run:
  src=a.init_run.resolve(); ck=src/(src/"latest-checkpoint.txt").read_text().strip()
  state=torch.load(ck/"trainer_state.pt",map_location="cpu",weights_only=False); optstate=state["optimizer"]
  m=GPT2LMHeadModel.from_pretrained(src/"final_model"); t=Tokenizer.from_file(str(src/"tokenizer"/"tokenizer.json"))
  trb=np.load(src/"tokenized/train.npy",mmap_mode="r"); vab=np.load(src/"tokenized/validation.npy",mmap_mode="r"); teb=np.load(src/"tokenized/test.npy",mmap_mode="r")
  if trb.shape[1]!=a.context: raise ValueError("Scratch cached context must match")
  kind="scratch_continuation"; modelid=None
 else:
  modelid=a.model_id; cache=Path("/onyx/data/p406/literary-editor/data/cache/huggingface"); cache.mkdir(parents=True,exist_ok=True); os.environ["HF_HOME"]=str(cache)
  t=AutoTokenizer.from_pretrained(modelid,cache_dir=cache,use_fast=True)
  if t.pad_token_id is None:t.pad_token=t.eos_token
  m=AutoModelForCausalLM.from_pretrained(modelid,cache_dir=cache); td=a.run_dir/"tokenized"
  trb=blocks(tr,t,a.context,td/"train.npy"); vab=blocks(va,t,a.context,td/"validation.npy"); teb=blocks(te,t,a.context,td/"test.npy"); kind="russian_pretrained_continuation"
 m.to(dev); m.config.use_cache=False; opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.1)
 if optstate:
  opt.load_state_dict(optstate)
  for g in opt.param_groups:g["lr"]=a.lr
 steps=math.ceil(len(trb)/a.batch); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(1,steps*a.epochs),eta_min=a.lr*.1)
 cfg={"kind":kind,"model_id":modelid,"epochs":a.epochs,"lr":a.lr,"batch":a.batch,"context":int(trb.shape[1]),"docs":{"train":len(tr),"validation":len(va),"test":len(te)},"blocks":{"train":len(trb),"validation":len(vab),"test":len(teb)},"gpu":torch.cuda.get_device_name(0)}
 (a.run_dir/"run_config.json").write_text(json.dumps(cfg,indent=2)+"\n"); start=evaluate(m,vab,a.batch,dev); (a.run_dir/"before.json").write_text(json.dumps(generation(m,t,dev),ensure_ascii=False,indent=2)+"\n")
 m.save_pretrained(a.run_dir/"initial",safe_serialization=True); save_tok(t,a.run_dir/"initial")
 best=start; best_ep=0; seen=0; begin=time.time()
 with (a.run_dir/"metrics.jsonl").open("w") as mf:
  for ep in range(1,a.epochs+1):
   order=torch.randperm(len(trb),generator=torch.Generator().manual_seed(42+ep)); total=n=0
   for i in range(0,len(order),a.batch):
    pos=order[i:i+a.batch].numpy(); x=torch.as_tensor(np.asarray(trb[pos],dtype=np.int64),device=dev); opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16): loss=m(input_ids=x,labels=x).loss
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sch.step(); total+=loss.item()*len(x); n+=len(x); seen+=x.numel()
   vl=evaluate(m,vab,a.batch,dev); r={"epoch":ep,"train_loss":total/n,"validation_loss":vl,"lr":sch.get_last_lr()[0],"tokens":seen,"elapsed_s":round(time.time()-begin,1)}
   mf.write(json.dumps(r)+"\n"); mf.flush(); print("EPOCH",json.dumps(r),flush=True)
   dest=a.run_dir/f"epoch-{ep:02d}"; m.save_pretrained(dest,safe_serialization=True); save_tok(t,dest); torch.save({"optimizer":opt.state_dict(),"epoch":ep},a.run_dir/f"epoch-{ep:02d}-optimizer.pt")
   if vl<best: best=vl; best_ep=ep; m.save_pretrained(a.run_dir/"best",safe_serialization=True); save_tok(t,a.run_dir/"best")
 if best_ep==0: m.save_pretrained(a.run_dir/"best",safe_serialization=True); save_tok(t,a.run_dir/"best")
 best_model=AutoModelForCausalLM.from_pretrained(a.run_dir/"best").to(dev)
 test=evaluate(best_model,teb,a.batch,dev); after=generation(best_model,t,dev)
 res={**cfg,"initial_validation_loss":start,"best_validation_loss":best,"best_epoch":best_ep,"final_validation_loss":evaluate(m,vab,a.batch,dev),"test_loss":test,"test_perplexity":math.exp(min(test,50)),"tokens_seen":seen,"elapsed_s":round(time.time()-begin,1),"best_generation":after}
 (a.run_dir/"results.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n"); print("RESULTS",json.dumps(res,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":main()
