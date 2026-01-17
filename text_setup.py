#!/usr/bin/env python
"""
Universal Study Buddy - Setup Validation Script
Ye script check karega ke sab kuch properly configured hai ya nahi.

Run with: python test_setup.py
"""

import sys
import os
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_status(check_name, passed, details=""):
    """Print check status"""
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"{status} | {check_name}")
    if details:
        print(f"     └─ {details}\n")


def main():
    """Run all validation checks"""
    
    print_header("🔍 Universal Study Buddy - Setup Validation")
    
    all_passed = True
    
    # ========== CHECK 1: Python Version ==========
    print_header("1️⃣ Python Version Check")
    
    py_version = sys.version_info
    py_string = f"{py_version.major}.{py_version.minor}.{py_version.micro}"
    
    if py_version.major >= 3 and py_version.minor >= 9:
        print_status("Python Version", True, f"Python {py_string} (OK)")
    else:
        print_status("Python Version", False, f"Python {py_string} (need 3.9+)")
        all_passed = False
    
    # ========== CHECK 2: Project Structure ==========
    print_header("2️⃣ Project Structure Check")
    
    required_dirs = [
        "src",
    ]
    
    required_files = [
        "app.py",
        "requirements.txt",
        "src/__init__.py",
        "src/config.py",
        "src/loaders.py",
        "src/vector_store.py",
        "src/rag_engine.py",
    ]
    
    for dir_name in required_dirs:
        exists = Path(dir_name).is_dir()
        print_status(f"Directory: {dir_name}", exists)
        if not exists:
            all_passed = False
    
    for file_name in required_files:
        exists = Path(file_name).is_file()
        print_status(f"File: {file_name}", exists)
        if not exists:
            all_passed = False
    
    # ========== CHECK 3: Environment Variables ==========
    print_header("3️⃣ Environment Variables Check")
    
    required_env_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_DEPLOYMENT_NAME",
        "AZURE_EMBEDDING_DEPLOYMENT_NAME",
    ]
    
    missing_vars = []
    for var in required_env_vars:
        exists = os.getenv(var) is not None
        status_msg = "Set" if exists else "Not set"
        print_status(f"Env var: {var}", exists, status_msg)
        if not exists:
            missing_vars.append(var)
            all_passed = False
    
    if missing_vars:
        print(f"\n⚠️  Missing variables detected!")
        print(f"Create .env file with these variables:")
        for var in missing_vars:
            print(f"   {var}=<your-value>")
    
    # ========== CHECK 4: Python Dependencies ==========
    print_header("4️⃣ Python Dependencies Check")
    
    required_packages = {
        "langchain": "1.0+",
        "langchain_openai": "0.1+",
        "streamlit": "1.28+",
        "chromadb": "0.4+",
        "pypdf": "4.0+",
        "pydantic": "2.0+",
    }
    
    for package in required_packages:
        try:
            __import__(package)
            print_status(f"Package: {package}", True, "Installed")
        except ImportError:
            print_status(f"Package: {package}", False, "Not installed")
            all_passed = False
    
    # ========== CHECK 5: Azure Configuration Validation ==========
    print_header("5️⃣ Azure Configuration Validation")
    
    try:
        from src.config import validate_azure_config
        is_valid, msg = validate_azure_config()
        print_status("Azure Config", is_valid, msg)
        if not is_valid:
            all_passed = False
    except Exception as e:
        print_status("Azure Config", False, f"Error: {str(e)}")
        all_passed = False
    
    # ========== CHECK 6: Import Test ==========
    print_header("6️⃣ Module Import Test")
    
    import_tests = [
        ("src.config", ["AzureConfig", "validate_azure_config"]),
        ("src.loaders", ["UniversalLoader"]),
        ("src.vector_store", ["VectorStoreManager"]),
        ("src.rag_engine", ["RAGEngine"]),
    ]
    
    for module_name, items in import_tests:
        try:
            module = __import__(module_name, fromlist=items)
            for item in items:
                hasattr(module, item)
            print_status(f"Import: {module_name}", True, "OK")
        except Exception as e:
            print_status(f"Import: {module_name}", False, f"Error: {str(e)}")
            all_passed = False
    
    # ========== CHECK 7: Streamlit Check ==========
    print_header("7️⃣ Streamlit Setup Check")
    
    try:
        import streamlit as st
        print_status("Streamlit Import", True, "OK")
    except Exception as e:
        print_status("Streamlit Import", False, f"Error: {str(e)}")
        all_passed = False
    
    # ========== SUMMARY ==========
    print_header("📋 Summary")
    
    if all_passed:
        print("""
✅ All checks passed! You're ready to go!

Next steps:
1. Make sure .env file is created with all values
2. Run: streamlit run app.py
3. Open: http://localhost:8501
4. Start loading content and chatting!

Happy learning! 🎓
        """)
        return 0
    else:
        print("""
❌ Some checks failed. Please fix the issues above.

Common fixes:
1. Install dependencies: pip install -r requirements.txt
2. Create .env file with Azure credentials
3. Verify project structure is correct
4. Check Python version is 3.9+

Need help? Check QUICKSTART.md or README.md
        """)
        return 1


if __name__ == "__main__":
    sys.exit(main())