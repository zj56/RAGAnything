#!/usr/bin/env python3
"""
RAG-Anything FastAPI Backend Service

This module provides a FastAPI backend for RAG-Anything, supporting:
1. File upload (images, Word, PDF, Markdown, etc.)
2. Document processing with RAG-Anything via raganything_example.py
3. RAG-based querying of processed documents
"""

import os
import sys
import asyncio
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Check PIL/Pillow installation
# Add project root directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import RAGAnything components
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.utils import EmbeddingFunc
from lightrag.llm.openai import openai_complete_if_cache, openai_embed

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="RAG-Anything API",
    description="API for RAG-Anything document processing and querying",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局RAG实例缓存
rag_instances: Dict[str, RAGAnything] = {}

# 数据模型
class QueryRequest(BaseModel):
    """Query request model"""
    question: str
    mode: str = "hybrid"
    file_name: Optional[str] = None

class QueryResponse(BaseModel):
    """Query response model"""
    answer: str
    status: str = "success"

class UploadResponse(BaseModel):
    """Upload response model"""
    message: str
    file_name: str
    file_size: int
    status: str

class UploadWithQueriesRequest(BaseModel):
    """Upload with queries request model"""
    file: UploadFile
    queries: List[str]

class UploadWithQueriesResponse(BaseModel):
    """Upload with queries response model"""
    message: str
    file_name: str
    file_size: int
    status: str
    query_results: List[Dict[str, str]]

# 健康检查端点
@app.get("/health")
async def health_check():
    """API health check endpoint"""
    return {"status": "ok", "message": "API service is running"}

# 创建RAG实例
async def create_rag_instance(working_dir: str = None, parser: str = None, file_name: str = None) -> RAGAnything:
    """Create and initialize a RAGAnything instance"""
    try:
        # 为每个文件创建独立的工作目录，避免不同文件内容混合
        if file_name:
            import hashlib
            file_hash = hashlib.md5(file_name.encode()).hexdigest()[:8]
            unique_working_dir = working_dir or f"./rag_storage_{file_hash}"
        else:
            unique_working_dir = working_dir or "./rag_storage"

        logger.info(f"Creating RAG instance with working_dir: {unique_working_dir}")

        # Create RAGAnything configuration
        config = RAGAnythingConfig(
            working_dir=unique_working_dir,
            parser=parser or "mineru",  # Parser selection: mineru or docling
            parse_method="auto",  # Parse method: auto, ocr, or txt
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
        )

        # Define LLM model function
        def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return openai_complete_if_cache(
                "qwen3-vl-plus",
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key="sk-32cdfb04577f482ab490eb7c7d45d9ef",
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                **kwargs,
            )

        # Define vision model function for image processing
        def vision_model_func(
            prompt,
            system_prompt=None,
            history_messages=[],
            image_data=None,
            messages=None,
            **kwargs,
        ):
            # If messages format is provided (for multimodal VLM enhanced query), use it directly
            if messages:
                return openai_complete_if_cache(
                    "qwen3-vl-plus",
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    api_key="sk-32cdfb04577f482ab490eb7c7d45d9ef",
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    **kwargs,
                )
            # Traditional single image format
            elif image_data:
                return openai_complete_if_cache(
                    "qwen3-vl-plus",
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=[
                        {"role": "system", "content": system_prompt}
                        if system_prompt
                        else None,
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_data}"
                                    },
                                },
                            ],
                        }
                        if image_data
                        else {"role": "user", "content": prompt},
                    ],
                    api_key="sk-32cdfb04577f482ab490eb7c7d45d9ef",
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    **kwargs,
                )
            # Pure text format
            else:
                return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

        # Define embedding function
        embedding_func = EmbeddingFunc(
            embedding_dim=4096,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts,
                model="Qwen3-Embedding-8B",
                api_key="NOT_NEED",
                base_url="http://localhost:8009/v1",
            ),
        )

        # Initialize RAGAnything
        rag = RAGAnything(
            config=config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
        )

        logger.info("RAG instance created successfully")
        return rag
    except Exception as e:
        logger.error(f"Error creating RAG instance: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create RAG instance: {str(e)}")



# 处理带查询的文件上传
@app.post("/upload-with-queries")
async def upload_file_with_queries(
    file: UploadFile = File(...),
    queries: str = Form(...),
    working_dir: Optional[str] = Form(None),
    parser: Optional[str] = Form(None)
):
    """File upload with queries endpoint"""
    try:
        logger.info(f"Received file upload request: {file.filename}, size: {file.size} bytes")

        # Parse queries from JSON string
        try:
            query_list = json.loads(queries)
            if not isinstance(query_list, list):
                raise ValueError("Queries must be a list")
        except json.JSONDecodeError:
            # If not valid JSON, treat as comma-separated string
            query_list = [q.strip() for q in queries.split(",") if q.strip()]

        if not query_list:
            raise HTTPException(status_code=400, detail="No queries provided")

        logger.info(f"Parsed queries: {query_list}")

        # Validate file format
        allowed_extensions = {
            '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp',
            '.doc', '.docx', '.ppt', '.pptx', '.xls', '.xlsx',
            '.pdf', '.md', '.txt', '.rtf', '.html', '.htm'
        }
        image_extensions = {
            '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.webp'
        }

        # 添加base64编码函数
        import base64
        def encode_image(image_path):
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")

        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(status_code=415, detail=f"Unsupported file format: {file_ext}")

        # Save uploaded file
        file_size = 0
        examples_dir = os.path.join(os.path.dirname(__file__), "uploads")
        os.makedirs(examples_dir, exist_ok=True)
        file_path = os.path.join(examples_dir, file.filename)

        with open(file_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # Read 1MB chunks
                buffer.write(chunk)
                file_size += len(chunk)

        logger.info(f"Received file with queries: {file.filename} ({file_size} bytes)")

        # Create a unique identifier for this upload (using timestamp + filename hash)
        import hashlib
        import time
        timestamp = str(int(time.time()))
        upload_id = hashlib.md5((file.filename + timestamp).encode()).hexdigest()[:8]

        # Create and cache RAG instance with upload-specific working directory
        # Don't use global rag_instances cache which causes issues with same filenames
        rag = await create_rag_instance(working_dir, parser, f"{file.filename}_{upload_id}")
        logger.info(f"Created RAG instance for upload: {upload_id} ({file.filename})")

        # Process document
        output_dir = os.path.join(os.path.dirname(__file__), "output", upload_id)
        os.makedirs(output_dir, exist_ok=True)

        # For images, use OCR parse method
        parse_method = "ocr" if file_ext in image_extensions else "auto"
        logger.info(f"Processing {file_ext} file with parse_method={parse_method}")

        # Handle image files with VLM processing
        base64_image = None  # 初始化base64_image变量
        if file_ext in image_extensions:

            try:
                # Parse the image document
                logger.info(f"Parsing image {file.filename} directly for VLM processing")
                content_list, md_content = await rag.parse_document(
                    file_path=str(file_path),
                    output_dir=output_dir,
                    parse_method=parse_method,
                    display_stats=True,
                )

                logger.info(f"Image parsed with {len(content_list)} content blocks")
                logger.info(f"Image md_content: {md_content}")
                # Process document completely for images as well to ensure LightRAG instance is initialized
                logger.info("Processing document completely to initialize LightRAG instance")
                await rag.process_document_complete(
                    file_path=file_path,
                    output_dir=output_dir,
                    parse_method=parse_method
                )
                logger.info(f"Document processed completely for image file: {file.filename}")

                # 将图片转换为base64编码
                logger.info(f"Encoding image to base64: {file.filename}")
                base64_image = encode_image(file_path)
                logger.info("Image encoded to base64 successfully")

                logger.info("Using VLM to directly process image queries")

            except Exception as e:
                logger.error(f"Error during image parsing: {str(e)}")
                # For images, we'll still attempt to answer queries even if parsing has issues
                logger.info(f"Continuing with VLM queries despite image parsing errors")

                # 将图片转换为base64编码
                try:
                    logger.info(f"Encoding image to base64: {file.filename}")
                    base64_image = encode_image(file_path)
                    logger.info("Image encoded to base64 successfully")
                except Exception as e1:
                    logger.error(f"Error encoding image to base64: {str(e1)}")
                    base64_image = None
                    logger.info("Unable to encode image to base64, will proceed without base64 image")

                # Try to initialize LightRAG instance manually
                try:
                    logger.info("Attempting to initialize LightRAG instance manually")
                    await rag.process_document_complete(
                        file_path=file_path,
                        output_dir=output_dir,
                        parse_method=parse_method
                    )
                    logger.info("Successfully initialized LightRAG instance manually")
                except Exception as e2:
                    logger.error(f"Error initializing LightRAG instance: {str(e2)}")
                    logger.info("Unable to initialize LightRAG instance, will provide error in query results")
        else:
            # For non-image files, use normal processing
            logger.info(f"Processing non-image file with process_document_complete: {file.filename}")
            await rag.process_document_complete(
                file_path=file_path,
                output_dir=output_dir,
                parse_method=parse_method
            )
            logger.info(f"Non-image file processed completely: {file.filename}")

        # Execute queries
        query_results = []
        for query in query_list:
            try:
                logger.info(f"Executing query for file {file.filename}: {query}")

                # 如果是图片且已成功转换为base64，使用base64调用其他接口
                if file_ext in image_extensions and base64_image:
                    logger.info(f"Using base64 image to call VLM API for query: {query}")

                    # 准备调用OpenAI兼容接口
                    from openai import OpenAI

                    client = OpenAI(
                        api_key="sk-32cdfb04577f482ab490eb7c7d45d9ef",
                        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    )

                    # 获取图片格式
                    image_format = file_ext[1:].lower()  # 去除点号并转为小写
                    if image_format == 'jpg':
                        image_format = 'jpeg'

                    completion = client.chat.completions.create(
                        model="qwen3-vl-plus",
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/{image_format};base64,{base64_image}"},
                                    },
                                    {"type": "text", "text": query},
                                ],
                            }
                        ],
                    )

                    result = completion.choices[0].message.content
                    logger.info(f"VLM API result for '{query}': {result[:100]}...")
                else:
                    # 非图片或base64转换失败，使用传统RAG查询
                    result = await rag.aquery(query, mode="hybrid")
                    logger.info(f"RAG query result for '{query}': {result[:100]}...")

                query_results.append({"query": query, "answer": result})
            except Exception as e:
                logger.error(f"Error processing query '{query}': {str(e)}")
                query_results.append({"query": query, "answer": f"Error: {str(e)}"})

        logger.info(f"Successfully processed file with queries: {file.filename}, generated {len(query_results)} results")

        return UploadWithQueriesResponse(
            message="File processed successfully with queries",
            file_name=file.filename,
            file_size=file_size,
            status="success",
            query_results=query_results
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing file with queries {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing file with queries: {str(e)}")

# 启动应用
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8901,
        reload=True
    )
