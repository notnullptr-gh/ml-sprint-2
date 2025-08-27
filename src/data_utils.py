import html
import re
import random
from tqdm import tqdm
import requests


def download_raw_dataset(dst):
    uri = 'https://code.s3.yandex.net/deep-learning/tweets.txt'
    response = requests.get(uri)

    # Проверка успешного запроса
    if response.status_code == 200:
        with open(dst, 'wb') as file:
            file.write(response.content)
        print('Файл успешно скачан')
    else:
        print(f'Ошибка при загрузке: {response.status_code}')

def allow(s):
    return all((
        not s.startswith('@'),
        not s.startswith('http://'),
        not s.startswith('https://'),
        not "#" in s,
    ))


def clean_data(src, dst):
    with open(src) as f:
        text = f.readlines()

    for idx in tqdm(range(len(text))):
        text[idx] = html.unescape(text[idx])
        text[idx] = " ".join([i.lower().strip() for i in text[idx].split() if allow(i)])
        text[idx] = re.sub(r'[^a-z0-9\s]', '', text[idx])

    with open(dst, "w") as f:
        f.write('\n'.join(text))


def make_sub_datasets(src, train_dst, val_dst, test_dst):
    with open(src) as f:
        text = f.readlines()

    random.shuffle(text)
    val_and_test_size = int(len(text) * 0.1)
    train = text[:-val_and_test_size * 2]
    val = text[-val_and_test_size * 2:-val_and_test_size]
    test = text[-val_and_test_size:]

    with open(train_dst, "w") as f:
        f.writelines(train)

    with open(val_dst, "w") as f:
        f.writelines(val)

    with open(test_dst, "w") as f:
        f.writelines(test)

def _load_data(src):
    with open(src) as f:
        return f.readlines()

def load_train():
    return _load_data("data/train.txt")

def load_val():
    return _load_data("data/val.txt")

def load_test():
    return _load_data("data/test.txt")


if __name__ == "__main__":
    download_raw_dataset('data/tweets.txt')
    clean_data("data/tweets.txt", "data/processed_dataset.txt") 
    make_sub_datasets("data/processed_dataset.txt", "data/train.txt", "data/val.txt", "data/test.txt")
