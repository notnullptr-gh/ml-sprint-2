import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer
from src.data_utils import load_train, load_val, load_test
from itertools import chain

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", cache_dir="models")


m = 0

raw_train_text = load_train()
raw_val_text = load_val()
raw_test_text = load_test()

from src.dataset import Dataset
from torch.utils.data import DataLoader

train_dataset = Dataset(raw_train_text, tokenizer)
val_dataset = Dataset(raw_val_text, tokenizer)

batch_size = 256

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size)



from src.model import Model

vocab_size = tokenizer.vocab_size

device = torch.device('cuda' if torch.cuda.is_available else 'cpu')
model = Model(vocab_size).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
criterion = nn.CrossEntropyLoss()

# Обучение
n_epochs = 10
for epoch in range(n_epochs):
    model.train()
    train_loss = 0.
    for x_batch, y_batch in tqdm(train_dataloader):
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        x_output = model(x_batch)
        loss = criterion(x_output, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_dataloader)
    #val_loss, val_acc = evaluate(model, val_loader)
    print(f"Epoch {epoch+1} | Train Loss: {train_loss:.3f}")


import evaluate

rouge = evaluate.load("rouge")

model.eval()
validation_results = []
refs = []
for x_batch, y_batch in tqdm(val_dataloader):
    with torch.no_grad():
        x_batch = x_batch.to(device)
        x_output = model(x_batch)
    pred_ids = x_output.argmax(dim=-1)

    for pred, target in zip(pred_ids, y_batch):
        pred_data = tokenizer.decode(pred, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        val_data = tokenizer.decode(target, skip_special_tokens=True, clean_up_tokenization_spaces=True)

        refs.append(pred_data)
        validation_results.append(val_data)

results = rouge.compute(predictions=validation_results, references=refs)
print('Metrics')
for k, v in results.items():
    print(f"{k}: {v:.4f}")

print("Examples")
cnt = 10
for i, data in enumerate(zip(validation_results, refs)):
    if i == cnt:
        break
    val, ref = data
    print(f'{val} {ref}')

torch.save(model, "models/text-autocompletion-last.pt")
