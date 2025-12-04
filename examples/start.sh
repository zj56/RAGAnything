#!/bin/bash
###
 # @Author: zj56 zj56@qq.com
 # @Date: 2025-12-02 22:59:57
 # @LastEditors: zj56 zj56@qq.com
 # @LastEditTime: 2025-12-02 23:08:19
 # @FilePath: \RAG-Anything\backend\start.sh
 # @Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
###

# 设置环境变量
export PYTHONPATH=$PYTHONPATH:$(dirname "$(dirname "$0")")

# 检查Python版本
echo "检查Python版本..."
python3 --version

# 安装依赖
echo "安装依赖..."
pip install -r requirements.txt

# 启动服务
echo "启动RAG-Anything服务..."
uvicorn app:app --host 0.0.0.0 --port 8901 --reload
