import os
import torch
import fasttext
from .model import AnyaLM
from .dictionary import AnyaDictionary


class AnyaConverter:
    def __init__(self, model_path: str, device="cpu"):
        model = AnyaLM.from_pretrained(model_path)
        self._model = model.to(device)
        dict_file_path = os.path.join(model_path, "anya-ft.bin")
        self._ft_model = fasttext.load_model(dict_file_path)
        self._dict = AnyaDictionary(model_path)
        self._device = device

        self._bos = "__BOS"
        self._first_embed = self.predict([self._bos])

    def embed(self, words: list):
        wt = []
        for word in words:
            wt.append(self._ft_model[word].tolist())
        return torch.tensor(wt).unsqueeze(0).to(self._device)

    def predict(self, words: list):
        wt = self.embed(words)
        y = self._model(inputs_embeds=wt)
        return y.logits

    def convert(self, text, top_k=5):
        word_tree = self._dict.build_word_tree(text)

        candidates = []
        for ym in word_tree[0]:
            next_idx = len(ym)
            for word in self._dict.gets(ym):
                words = [self._bos, word]
                embed = self.embed(word)
                loss = self._model.loss_func(self._first_embed, embed)
                candidates.append((loss.item(), words, next_idx))

        fixed = []
        while True:
            cand_tmp = []
            for pre in candidates:
                if pre[2] >= len(text):
                    continue

                pred = self.predict(pre[1])
                for ym in word_tree[pre[2]]:
                    next_idx = pre[2] + len(ym)
                    for word in self._dict.gets(ym):
                        words = pre[1] + [word]
                        embed = self.embed([word])
                        loss = self._model.loss_func(pred, embed)
                        if next_idx < len(text):
                            cand_tmp.append((loss.item(), words, next_idx))
                        else:
                            fixed.append((loss.item(), words, next_idx))

            if len(cand_tmp) > 0:
                candidates = sorted(cand_tmp)[:top_k]
            else:
                break

        fixed_words = ""
        for word in sorted(fixed)[0][1][1:]:
            fixed_words += word

        return fixed_words
