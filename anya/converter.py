from .model import AnyaLM
from .dictionary import AnyaDictionary


class AnyaConverter:
    def __init__(self, model: AnyaLM, device="cpu"):
        self._dict = AnyaDictionary(model=model, device=device)

        self._bos = -1
        self._first_embed = self._dict.predict([self._bos])

    def convert(self, text, top_k=5):
        word_tree = self._dict.build_word_tree(text)

        candidates = []
        for ym in word_tree[0]:
            next_idx = len(ym)
            for wid in self._dict.gets(ym):
                words = [self._bos, wid]
                embed = self._dict.embed([wid])
                loss = self._dict.loss(self._first_embed, embed)
                candidates.append((loss.item(), words, next_idx, [self._dict.surface(wid) for wid in words]))

        fixed = []
        while True:
            cand_tmp = []
            for pre in candidates:
                if pre[2] >= len(text):
                    continue

                pred = self._dict.predict(pre[1])
                for ym in word_tree[pre[2]]:
                    next_idx = pre[2] + len(ym)
                    for wid in self._dict.gets(ym):
                        words = pre[1] + [wid]
                        embed = self._dict.embed([wid])
                        loss = self._dict.loss(pred, embed)
                        if next_idx < len(text):
                            cand_tmp.append((loss.item(), words, next_idx, [self._dict.surface(wid) for wid in words]))
                        else:
                            fixed.append((loss.item(), words, next_idx, [self._dict.surface(wid) for wid in words]))

            if len(cand_tmp) > 0:
                candidates = sorted(cand_tmp)[:top_k]
            else:
                break

        fixed_words = ""
        for word in sorted(fixed)[0][3][1:]:
            fixed_words += word

        return fixed_words
