# ANYA
LLMかな漢字変換『ANYA』  

## モデル、及び辞書ファイルのダウンロード
下記の場所からモデルファイル及び辞書ファイルをダウンロードしてください  
https://www.dropbox.com/sh/i6y5wqhdccb4kur/AAA-a733IiDASpQe9mQk4vUYa?dl=0

* model.safetensors
* config.json
* anya_dict.pb
* anya-ft.bin

ダウンロードしたモデルファイルは AnyaLM 下に配置してください  
（ファイル数ちょっと多いので後でなんとかします。。。）  

## Install
```shell
python setup.py install
```

## Run
#### サーバー側の起動
```shell
anya -m AnyaLM
```
`-m` オプションは、モデル配置パスを指します  

#### お試しクライアントの起動
```shell
python client.py
```

### from docker
```shell
docker run -d -p 30055:30055 -v $HOME/.local/share/anya:/opt/anya/AnyaLM ghcr.io/anya-im/anya -m /opt/anya/AnyaLM
```

※ 起動方法は今後変わることが想定されます
