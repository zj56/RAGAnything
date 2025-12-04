#!/usr/bin/env python
"""
Example script demonstrating the integration of MinerU parser with RAGAnything

This example shows how to:
1. Process documents with RAGAnything using MinerU parser
2. Perform pure text queries using aquery() method
3. Perform multimodal queries with specific multimodal content using aquery_with_multimodal() method
4. Handle different types of multimodal content (tables, equations) in queries
"""

import os
import argparse
import asyncio
import logging
import logging.config
from pathlib import Path
import ipdb
# Add project root directory to Python path with highest priority
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug
from raganything import RAGAnything, RAGAnythingConfig

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=False)


def configure_logging(console_output=True):
    """Configure logging for the application"""
    # Get log directory path from environment variable or use current directory
    log_dir = os.getenv("LOG_DIR", os.getcwd())
    log_file_path = os.path.abspath(os.path.join(log_dir, "raganything_example.log"))

    os.makedirs(os.path.dirname(log_dir), exist_ok=True)

    # Get log file max size and backup count from environment variables
    log_max_bytes = int(os.getenv("LOG_MAX_BYTES", 10485760))  # Default 10MB
    log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", 5))  # Default 5 backups

    handlers = {
        "file": {
            "formatter": "detailed",
            "class": "logging.handlers.RotatingFileHandler",
            "filename": log_file_path,
            "maxBytes": log_max_bytes,
            "backupCount": log_backup_count,
            "encoding": "utf-8",
        },
    }

    # Only add console handler if console output is enabled
    if console_output:
        handlers["console"] = {
            "formatter": "default",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stderr",
        }

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(levelname)s: %(message)s",
                },
                "detailed": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                },
            },
            "handlers": handlers,
            "loggers": {
                "lightrag": {
                    "handlers": list(handlers.keys()),
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )

    # Set the logger level to INFO
    logger.setLevel(logging.INFO)
    # Enable verbose debug if needed
    set_verbose_debug(os.getenv("VERBOSE", "false").lower() == "true")


async def process_with_rag(
    file_path: str,
    output_dir: str,
    api_key: str,
    base_url: str = None,
    working_dir: str = None,
    parser: str = None,
    queries: list = None,
):
    """
    Process document with RAGAnything

    Args:
        file_path: Path to the document
        output_dir: Output directory for RAG results
        api_key: OpenAI API key
        base_url: Optional base URL for API
        working_dir: Working directory for RAG storage
    """
    try:
        # Create RAGAnything configuration
        config = RAGAnythingConfig(
            working_dir=working_dir or "./rag_storage",
            parser=parser,  # Parser selection: mineru or docling
            parse_method="auto",  # Parse method: auto, ocr, or txt
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
        )

        # Define LLM model function
        def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return openai_complete_if_cache(
                # "gpt-4o-mini",
                "Qwen3-VL-30B-A3B",
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                # api_key=api_key,
                # base_url=base_url,
                api_key="NOT_NEED",
                base_url="http://127.0.0.1:4922/v1",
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
                    # "gpt-4o",
                    "Qwen3-VL-30B-A3B",
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    # api_key=api_key,
                    # base_url=base_url,
                    api_key="NOT_NEED",
                    base_url="http://127.0.0.1:4922/v1",
                    **kwargs,
                )
            # Traditional single image format
            elif image_data:
                return openai_complete_if_cache(
                    # "gpt-4o",
                    "Qwen3-VL-30B-A3B",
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
                    # api_key=api_key,
                    # base_url=base_url,
                    api_key="NOT_NEED",
                    base_url="http://127.0.0.1:4922/v1",
                    **kwargs,
                )
            # Pure text format
            else:
                return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

        # Define embedding function - using environment variables for configuration
        embedding_dim = int(os.getenv("EMBEDDING_DIM", "3072"))
        embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

        embedding_func = EmbeddingFunc(
            embedding_dim=4096,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts,
                # model=embedding_model,
                # api_key=api_key,
                # base_url=base_url,
                model="Qwen3-Embedding-8B",  # 移除前导斜杠
                api_key="NOT_NEED",
                base_url="http://localhost:8009/v1",  # 修改为正确的base_url格式
            ),
        )

        # Initialize RAGAnything with new dataclass structure
        rag = RAGAnything(
            config=config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
        )
        # ipdb.set_trace()
        # Process document
        await rag.process_document_complete(
            file_path=file_path, output_dir=output_dir, parse_method="auto"
        )

        # # Example queries - demonstrating different query approaches
        # logger.info("\nQuerying processed document:")

        # # 1. Pure text queries using aquery()
        # text_queries = [
        #     "What is the main content of the document?",
        #     "What are the key topics discussed?",
        # ]

        # for query in text_queries:
        #     logger.info(f"\n[Text Query]: {query}")
        #     result = await rag.aquery(query, mode="hybrid")
        #     logger.info(f"Answer: {result}")

                # Use provided queries or default queries
        if queries is None:
            # Default queries if none provided
            text_queries = [
                "文档的主要内容是什么？",
                "讨论了哪些关键主题？",
            ]
        else:
            text_queries = queries

        # Store results for return
        query_results = []

        for query in text_queries:
            logger.info(f"\n[Text Query]: {query}")
            result = await rag.aquery(query, mode="hybrid")
            logger.info(f"Answer: {result}")
            query_results.append({
                "query": query,
                "answer": result
            })
        return query_results
        # Return processing results with complete structure


        # # 2. Multimodal query with specific multimodal content using aquery_with_multimodal()
        # logger.info(
        #     "\n[Multimodal Query]: Analyzing performance data in context of document"
        # )
        # multimodal_result = await rag.aquery_with_multimodal(
        #     "Compare this performance data with any similar results mentioned in the document",
        #     multimodal_content=[
        #         {
        #             "type": "table",
        #             "table_data": """Method,Accuracy,Processing_Time
        #                         RAGAnything,95.2%,120ms
        #                         Traditional_RAG,87.3%,180ms
        #                         Baseline,82.1%,200ms""",
        #             "table_caption": "Performance comparison results",
        #         }
        #     ],
        #     mode="hybrid",
        # )
        # logger.info(f"Answer: {multimodal_result}")

        # # 3. Another multimodal query with equation content
        # logger.info("\n[Multimodal Query]: Mathematical formula analysis")
        # equation_result = await rag.aquery_with_multimodal(
        #     "Explain this formula and relate it to any mathematical concepts in the document",
        #     multimodal_content=[
        #         {
        #             "type": "equation",
        #             "latex": "F1 = 2 \\cdot \\frac{precision \\cdot recall}{precision + recall}",
        #             "equation_caption": "F1-score calculation formula",
        #         }
        #     ],
        #     mode="hybrid",
        # )
        # logger.info(f"Answer: {equation_result}")

    except Exception as e:
        logger.error(f"Error processing with RAG: {str(e)}")
        import traceback

        logger.error(traceback.format_exc())

        # Return error structure for consistency



def main():
    """Main function to run the example"""


    parser = argparse.ArgumentParser(description="MinerU RAG Example")
    parser.add_argument("file_path", help="Path to the document to process")
    parser.add_argument(
        "--working_dir", "-w", default="./rag_storage", help="Working directory path"
    )
    parser.add_argument(
        "--output", "-o", default="./output", help="Output directory path"
    )
    parser.add_argument(
        "--api-key",
        # default=os.getenv("LLM_BINDING_API_KEY"),
        default="123",
        help="OpenAI API key (defaults to LLM_BINDING_API_KEY env var)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BINDING_HOST"),
        help="Optional base URL for API",
    )
    parser.add_argument(
        "--parser",
        default=os.getenv("PARSER", "mineru"),
        help="Optional base URL for API",
    )
    parser.add_argument(
        "--queries", "-q",
        nargs="+",
        help="Custom queries to execute (space-separated). If not provided, default queries will be used.",
    )

    args = parser.parse_args()

    # Configure logging with or without console output based on JSON output flag
    if args.json_output:
        # Disable console output for JSON output mode
        configure_logging(console_output=False)
    else:
        # Enable console output for normal mode
        configure_logging(console_output=True)

    # Check if API key is provided
    if not args.api_key:
        logger.error("Error: OpenAI API key is required")
        logger.error("Set api key environment variable or use --api-key option")

        # Return consistent error structure

    # Create output directory if specified
    if args.output:
        os.makedirs(args.output, exist_ok=True)

    # # Process with RAG
    # asyncio.run(
    #     process_with_rag(
    #         args.file_path,
    #         args.output,
    #         args.api_key,
    #         args.base_url,
    #         args.working_dir,
    #         args.parser,
    #     )
    # )
        # Process with RAG and get results
    results = asyncio.run(
        process_with_rag(
            args.file_path,
            args.output,
            args.api_key,
            args.base_url,
            args.working_dir,
            args.parser,
            args.queries,  # Pass custom queries
        )
    )


if __name__ == "__main__":
    main()

