"""
Universal document loaders for YouTube, PDF, and Web sources.
Yahan YouTube, PDF aur Web se documents load honge.
"""

import os
from typing import List, Optional
from urllib.parse import urlparse, parse_qs
import logging

from langchain_community.document_loaders import (
    YoutubeLoader,
    PyPDFLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


class UniversalLoader:
    """Universal loader for YouTube, PDF, and Web content"""

    @staticmethod
    def extract_youtube_video_id(url: str) -> Optional[str]:
        """
        YouTube URL se video ID nikalo.
        Supports: youtube.com?v=ID aur youtu.be/ID
        """
        try:
            parsed = urlparse(url)
            if "youtube.com" in parsed.netloc:
                return parse_qs(parsed.query).get("v", [None])[0]
            elif "youtu.be" in parsed.netloc:
                return parsed.path.lstrip("/")
            return None
        except Exception as e:
            logger.error(f"Video ID extraction failed: {str(e)}")
            return None

    # @staticmethod
    # def load_youtube(url: str) -> tuple[List[Document], Optional[str]]:
    #     """
    #     YouTube transcript load karo with metadata.
    #     Returns: (documents, error_message)
    #     """
    #     try:
    #         video_id = UniversalLoader.extract_youtube_video_id(url)
    #         if not video_id:
    #             return [], "Invalid YouTube URL format (try youtube.com?v=... or youtu.be/...)"

    #         loader = YoutubeLoader.from_youtube_url(url, add_video_info=False,language=["ur", "hi", "en", "en-US", "en-GB"], translation="en")
    #         docs = loader.load()

    #         if not docs:
    #             return [], "No transcript found for this video (might be disabled)"

    #         # Add custom metadata
    #         for doc in docs:
    #             doc.metadata["source_type"] = "youtube"
    #             doc.metadata["url"] = url
    #             doc.metadata["video_id"] = video_id

    #         logger.info(f"✅ Loaded {len(docs)} chunks from YouTube: {docs[0].metadata.get('title', 'Unknown')}")
    #         return docs, None

    #     except Exception as e:
    #         error_msg = f"YouTube loading failed: {str(e)}"
    #         logger.error(error_msg)
    #         return [], error_msg
    
    @staticmethod
    def load_youtube(url: str) -> tuple[List[Document], Optional[str]]:
        """
        YouTube transcript load  with smart fallback logic.
        Returns: (documents, error_message)
        """
        try:
            video_id = UniversalLoader.extract_youtube_video_id(url)
            if not video_id:
                return [], "Invalid YouTube URL format (try youtube.com?v=... or youtu.be/...)"

            # --- SMART LOGIC START ---
            try:
                # Plan A: try to  Urdu/Hindi lecture or video Translate in  Englis
                loader = YoutubeLoader.from_youtube_url(
                    url, 
                    add_video_info=False,
                    language=["ur", "hi", "en", "en-US", "en-GB"], 
                    translation="en"
                )
                docs = loader.load()
            
            except Exception as translation_error:
                # Plan B: if Translation fail  (means video is already in English )
                # so simple load without translation 
                logger.warning(f"Translation failed, trying native language. Error: {translation_error}")
                
                loader = YoutubeLoader.from_youtube_url(
                    url, 
                    add_video_info=False,
                    language=["en", "en-US", "en-GB", "ur", "hi"]
                    # missing line :  'translation="en"' 
                )
                docs = loader.load()
            # --- SMART LOGIC END ---

            if not docs:
                return [], "No transcript found for this video (might be disabled)"

            # Add custom metadata
            for doc in docs:
                doc.metadata["source_type"] = "youtube"
                doc.metadata["url"] = url
                doc.metadata["video_id"] = video_id

            logger.info(f"✅ Loaded {len(docs)} chunks from YouTube")
            return docs, None

        except Exception as e:
            error_msg = f"YouTube loading failed: {str(e)}"
            logger.error(error_msg)
            return [], error_msg

    @staticmethod
    def load_pdf(file_path: str) -> tuple[List[Document], Optional[str]]:
        """
        PDF file load.
        Returns: (documents, error_message)
        """
        try:
            if not os.path.exists(file_path):
                return [], f"File not found: {file_path}"

            loader = PyPDFLoader(file_path)
            docs = loader.load()

            if not docs:
                return [], "PDF file empty or not readable."

            # Add custom metadata
            for doc in docs:
                doc.metadata["source_type"] = "pdf"
                doc.metadata["source_file"] = os.path.basename(file_path)
                doc.metadata["file_path"] = file_path

            logger.info(f"✅ Loaded {len(docs)} pages from PDF: {os.path.basename(file_path)}")
            return docs, None

        except Exception as e:
            error_msg = f"PDF loading failed: {str(e)}"
            logger.error(error_msg)
            return [], error_msg

    @staticmethod
    def load_web(url: str) -> tuple[List[Document], Optional[str]]:
        """
        Web page content load karo.
        Returns: (documents, error_message)
        """
        try:
            # Basic URL validation
            parsed = urlparse(url)
            if not parsed.scheme:
                return [], "URL must start with http:// or https://"
            if not parsed.netloc:
                return [], "Invalid URL format"

            loader = WebBaseLoader(url)
            docs = loader.load()

            if not docs:
                return [], "Web page empty ya readable nahi hai"

            # Add custom metadata
            for doc in docs:
                doc.metadata["source_type"] = "web"
                doc.metadata["url"] = url
                doc.metadata["source_domain"] = parsed.netloc

            logger.info(f"✅ Loaded {len(docs)} chunks from Web: {url}")
            return docs, None

        except Exception as e:
            error_msg = f"Web loading failed: {str(e)}"
            logger.error(error_msg)
            return [], error_msg

    @staticmethod
    def load_content(source_type: str, source_input: str) -> tuple[List[Document], Optional[str]]:
        """
        Generic loader jo type ke hisaab se load kare.
        source_type: "youtube", "pdf", "web"
        source_input: URL ya file path
        """
        source_type = source_type.lower().strip()

        if source_type == "youtube":
            return UniversalLoader.load_youtube(source_input)
        elif source_type == "pdf":
            return UniversalLoader.load_pdf(source_input)
        elif source_type == "web":
            return UniversalLoader.load_web(source_input)
        else:
            return [], f"Unknown source type: {source_type}. Use 'youtube', 'pdf', or 'web'"