
from tqdm import tqdm
import torch
from torch.utils.data import Dataset as TorchDataset
from multiprocessing import Pool


class Dataset(TorchDataset):
    def __init__(self, texts, tokenizer, max_length=20):
        self._samples = []
        self._tokenizer = tokenizer
        self._max_length = max_length

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        encodings = tokenizer(
            texts,
            add_special_tokens=False,
            max_length=max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        begin = int(self._max_length / 4 * 3)
        end = self._max_length
        for tokens in encodings['input_ids']:
            for i in range(begin, end):
                context = tokens[:i]
                padded_context = torch.nn.functional.pad(
                    context,
                    (self._max_length-1 - i, 0),
                    value=tokenizer.pad_token_id
                )
                self._samples.append((
                    padded_context,
                    tokens[i]
                ))

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        x, y = self._samples[idx]
        return torch.tensor(x), torch.tensor(y)

