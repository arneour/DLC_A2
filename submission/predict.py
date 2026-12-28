import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    def __init__(self, vocab_size, kernel=5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, n):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.rnn = nn.LSTM(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, n):
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.fc(h[-1]).squeeze(1)


def encode(items, vocab, L):
    x = np.zeros((len(items), L), dtype=np.int64)
    n = np.ones(len(items), dtype=np.int64)
    for i, item in enumerate(items):
        ids = [vocab.get(t, 1) for t in item[:L]]
        x[i, :len(ids)] = ids
        n[i] = max(len(ids), 1)
    return torch.from_numpy(x), torch.from_numpy(n)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    if "url" in df.columns:
        items, path, Model = df["url"].astype(str).str.strip().tolist(), "models/cnn.pt", CharCNN
    elif "events" in df.columns:
        items = [re.findall(r"E\d+", str(s)) for s in df["events"]]
        path, Model = "models/lstm.pt", LogLSTM
    else:
        sys.exit("The input needs a column url or events")

    ck = torch.load(path)
    model = Model(len(ck["vocab"]) + 2)
    model.load_state_dict(ck["state"])
    model.eval()
    x, n = encode(items, ck["vocab"], ck["L"])
    with torch.no_grad():
        score = torch.sigmoid(model(x, n)).numpy()

    df["score"] = score.round(4)
    df["alert"] = (score >= ck["threshold"]).astype(int)
    df.to_csv(out_path, index=False)
    print("threshold:", round(ck["threshold"], 3), "| alerts:", df["alert"].sum(), "of", len(df))
    print(df.head(10).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
