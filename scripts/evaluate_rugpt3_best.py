import json,math
from pathlib import Path
import numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
run=Path("/onyx/data/p406/literary-editor/data/runs/pretrain_rugpt3medium_fineweb2_5k_seed42_001")
tok=AutoTokenizer.from_pretrained(run/"best",use_fast=True)
m=AutoModelForCausalLM.from_pretrained(run/"best").cuda().eval()
dev=torch.device("cuda")
def loss(path):
 b=np.load(path,mmap_mode="r"); total=count=0
 with torch.inference_mode():
  for i in range(0,len(b),4):
   x=torch.as_tensor(np.asarray(b[i:i+4],dtype=np.int64),device=dev)
   with torch.autocast("cuda",dtype=torch.bfloat16): y=m(input_ids=x,labels=x).loss
   total+=y.item()*len(x); count+=len(x)
 return total/count
v=loss(run/"tokenized/validation.npy"); t=loss(run/"tokenized/test.npy")
out=[]
for prompt in ["В тот вечер писатель вернулся домой и","Старый дом стоял на краю деревни, где"]:
 ids=tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids.cuda(); modes={}
 for name,opt in [("greedy",{"do_sample":False}),("controlled",{"do_sample":True,"temperature":.8,"top_p":.9,"repetition_penalty":1.15,"no_repeat_ngram_size":3})]:
  with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
   x=m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=80,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id or tok.eos_token_id,**opt)[0].tolist()
  grams=[tuple(x[i:i+3]) for i in range(max(0,len(x)-2))]
  modes[name]={"text":tok.decode(x,skip_special_tokens=True),"distinct_trigram_ratio":len(set(grams))/max(1,len(grams)),"repeated_trigrams":len(grams)-len(set(grams))}
 out.append({"prompt":prompt,**modes})
res={"checkpoint":"best (validation epoch 1)","validation_loss":v,"test_loss":t,"test_perplexity":math.exp(t),"generation":out}
(run/"best_evaluation.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(res,ensure_ascii=False,indent=2))
