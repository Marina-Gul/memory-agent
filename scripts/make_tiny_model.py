# Builds a tiny randomly initialised Llama model + word-level tokenizer offline (for smoke tests only;
# its outputs are gibberish). Usage: python scripts/make_tiny_model.py OUT_DIR data/twins_example.json
import sys, json
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
import torch
out = sys.argv[1]; corpus = json.load(open(sys.argv[2]))
texts = [s["transcript"] for c in corpus["candidates"] for s in c["sessions"]] * 5
tok = Tokenizer(models.WordLevel(unk_token="<unk>")); tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["<unk>","<s>","</s>","<pad>"]))
ft = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="<pad>")
ft.chat_template = "{% for m in messages %}<s> {{ m['role'] }} : {{ m['content'] }} </s> {% endfor %}{% if add_generation_prompt %}<s> assistant : {% endif %}"
torch.manual_seed(0)
m = LlamaForCausalLM(LlamaConfig(vocab_size=len(ft), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, pad_token_id=3))
m.save_pretrained(out); ft.save_pretrained(out); print("saved", out)
