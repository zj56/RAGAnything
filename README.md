# RAG

###  部署VLM

~~~
#模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct',local_dir="/home/zj/Qwen2.5-VL-7B-Instruct")
~~~

~~~
REPOSITORY         TAG       IMAGE ID       CREATED        SIZE
vllm/vllm-openai   v0.8.2    a48077ea8dbf   8 months ago   16.9GB
~~~

~~~
sudo docker run -d   --gpus '"device=1,2"'  --shm-size=2g  -p 12800:8000   --name Qwen2.5-VL-7B-Instruct   -v /home/zj/Qwen2.5-VL-7B-Instruct:/model --rm  vllm/vllm-openai:v0.8.2   --model /model   --port 8000   --host 0.0.0.0   --served-model-name Qwen2.5-VL-7B-Instruct   --tensor-parallel-size 1   --gpu-memory-utilization 0.95   --trust-remote-code --tensor-parallel-size 2
~~~

### 部署MinerU

~~~
https://opendatalab.github.io/MinerU/quick_start/docker_deployment/#build-docker-image-using-dockerfile
~~~

~~~
wget https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docker/global/Dockerfile
docker build -t mineru:latest -f Dockerfile .



wget https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docker/compose.yaml
docker compose -f compose.yaml --profile openai-server up -d

mineru -p <input_path> -o <output_path> -b vlm-http-client -u http://<server_ip>:30000
~~~

### 部署embedding

~~~
#模型下载
from modelscope import snapshot_download
# model_dir = snapshot_download('iic/nlp_gte_sentence-embedding_chinese-base',local_dir="./nlp_gte_sentence-embedding_chinese-base")

docker run -d --gpus '"device=0"' -p 12500:8000 \
  --name nlp_gte_sentence-embedding_chinese-base \
  -v /home/zj/nlp_gte_sentence-embedding_chinese-base:/model \
  vllm/vllm-openai:v0.8.2 \
  --model /model \
  --task embedding \
  --served-model-name nlp_gte_sentence-embedding_chinese-base \
  --max-model-len 512 \
  --trust-remote-code
~~~


