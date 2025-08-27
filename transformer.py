import torch
import evaluate
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.data_utils import load_train, load_val, load_test
from src.dataset import Dataset
from torch.utils.data import DataLoader

# загрузка модели и токенизатора
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
  

#raw_train_text = load_train()
raw_val_text = load_val()[:50]
#raw_test_text = load_test()

#train_dataset = Dataset(raw_train_text, tokenizer)
val_dataset = Dataset(raw_val_text, tokenizer)

tokenized_texts, references = list(zip(*val_dataset))
generated_texts = []

for inputs in tqdm(tokenized_texts):
    # Convert to proper tensor format if needed
    if not isinstance(inputs, torch.Tensor):
        inputs = torch.tensor(inputs)
    
    # Add batch dimension if missing
    if len(inputs.shape) == 1:
        inputs = inputs.unsqueeze(0)
        
    # Create attention mask (all 1s)
    attention_mask = torch.ones_like(inputs)
    
    with torch.no_grad():
        result = model.generate(
            input_ids=inputs,
            attention_mask=attention_mask,
            max_length=128,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True
        )
    
    pred = tokenizer.decode(result[0], skip_special_tokens=True)
    generated_texts.append(pred)

if not isinstance(references[0], str):
    # If they're tensors, convert to lists of integers
    if isinstance(references[0], torch.Tensor):
        references = [ref.tolist() for ref in references]
    
    # Decode token IDs to text
    references = [tokenizer.decode(ref, skip_special_tokens=True) for ref in references]

rouge = evaluate.load("rouge")

# Подсчёт метрик
results = rouge.compute(predictions=generated_texts, references=references)
print('Metrics')
for k, v in results.items():
    print(f"{k}: {v:.4f}")

# пример сгенерированного саммари
print('Generated text examples:')
print(generated_texts[0]) 
