# 🔍 Information Retrieval System

A **Streamlit-based Information Retrieval application** that allows users to efficiently search and explore data through an interactive interface.
Designed with simplicity, modularity, and reproducibility in mind.

---

## 🚀 Features

* 📊 Interactive UI built with **Streamlit**
* ⚡ Fast and efficient query handling
* 🧩 Modular Python scripts for easy extension
* 🔐 Secure configuration using `.env`
* 📦 Lightweight and easy to set up

---

## 🛠️ Tech Stack

* **Python 3.8+**
* **Streamlit**
* Other dependencies listed in `requirements.txt`

---

## 📋 Prerequisites

* Python 3.8 or newer
* Git installed on your system

---

## ⚙️ Installation

1. **Clone the repository**

```bash
git clone https://github.com/Dileep-3dev/information_retrieval.git
cd information_retrieval
```

2. **Create a virtual environment**

```bash
python -m venv .venv
```

3. **Activate the virtual environment**

```bash
# Windows
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

4. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

## 🔑 Configuration

Create a `.env` file in the root directory (if required):

```env
API_KEY=your_api_key_here
OTHER_SETTING=value
```

> ⚠️ `.env` is ignored via `.gitignore`, so your secrets remain safe.

---

## ▶️ Running the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

Optional arguments (if supported):

```bash
streamlit run app.py -- --input data/input.json --mode quick
```

---

## 🧠 How It Works

1. User enters a query via the Streamlit interface
2. The system processes the input
3. Relevant information is retrieved and displayed

---

## 📁 Project Structure

```
information_retrieval/
│── app.py                # Main application entry point
│── requirements.txt      # Dependencies
│── README.md             # Documentation
│── list_models.py        # Utility script
│── diag.py               # Diagnostic/helper script
```

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork the repo and submit a pull request.

---

## 👨‍💻 Author

**Dileep M**
GitHub: https://github.com/Dileep-3dev
