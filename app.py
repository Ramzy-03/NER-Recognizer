import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import re
import gc
import warnings
import torch
import torch.nn as nn
import pickle
import time
import os

warnings.filterwarnings('ignore')

# ── Model Architecture ───────────────────────────────────────────────────────
def log_sum_exp(vec):
    max_score = vec[0, torch.argmax(vec)]
    max_score_broadcast = max_score.view(1, -1).expand(1, vec.size()[1])
    return max_score + torch.log(torch.sum(torch.exp(vec - max_score_broadcast)))

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_to_ix, embedding_dim, hidden_dim):
        super(BiLSTM_CRF, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tag_to_ix = tag_to_ix
        self.tagset_size = len(tag_to_ix)

        self.word_embeds = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2, num_layers=1, bidirectional=True)
        self.hidden2tag = nn.Linear(hidden_dim, self.tagset_size)

        self.transitions = nn.Parameter(torch.randn(self.tagset_size, self.tagset_size))
        self.transitions.data[tag_to_ix["<START>"], :] = -10000
        self.transitions.data[:, tag_to_ix["<STOP>"]] = -10000

    def init_hidden(self):
        return (torch.randn(2, 1, self.hidden_dim // 2).to(next(self.parameters()).device),
                torch.randn(2, 1, self.hidden_dim // 2).to(next(self.parameters()).device))

    def _forward_alg(self, feats):
        init_alphas = torch.full((1, self.tagset_size), -10000.).to(feats.device)
        init_alphas[0][self.tag_to_ix["<START>"]] = 0.
        forward_var = init_alphas
        for feat in feats:
            alphas_t = []
            for next_tag in range(self.tagset_size):
                emit_score = feat[next_tag].view(1, -1).expand(1, self.tagset_size)
                trans_score = self.transitions[next_tag].view(1, -1)
                next_tag_var = forward_var + trans_score + emit_score
                alphas_t.append(log_sum_exp(next_tag_var).view(1))
            forward_var = torch.cat(alphas_t).view(1, -1)
        terminal_var = forward_var + self.transitions[self.tag_to_ix["<STOP>"]]
        alpha = log_sum_exp(terminal_var)
        return alpha

    def _get_lstm_features(self, sentence):
        self.hidden = self.init_hidden()
        embeds = self.word_embeds(sentence).view(len(sentence), 1, -1)
        lstm_out, self.hidden = self.lstm(embeds)
        lstm_out = lstm_out.view(len(sentence), self.hidden_dim)
        lstm_feats = self.hidden2tag(lstm_out)
        return lstm_feats

    def _viterbi_decode(self, feats):
        backpointers = []
        init_vvars = torch.full((1, self.tagset_size), -10000.).to(feats.device)
        init_vvars[0][self.tag_to_ix["<START>"]] = 0
        forward_var = init_vvars
        for feat in feats:
            bptrs_t = []
            vvars_t = []
            for next_tag in range(self.tagset_size):
                next_tag_var = forward_var + self.transitions[next_tag]
                best_tag_id = torch.argmax(next_tag_var)
                bptrs_t.append(best_tag_id)
                vvars_t.append(next_tag_var[0][best_tag_id].view(1))
            forward_var = (torch.cat(vvars_t) + feat).view(1, -1)
            backpointers.append(bptrs_t)
        terminal_var = forward_var + self.transitions[self.tag_to_ix["<STOP>"]]
        best_tag_id = torch.argmax(terminal_var)
        path_score = terminal_var[0][best_tag_id]
        best_path = [best_tag_id]
        for bptrs_t in reversed(backpointers):
            best_tag_id = bptrs_t[best_tag_id]
            best_path.append(best_tag_id)
        start = best_path.pop()
        best_path.reverse()
        return path_score, best_path

    def forward(self, sentence):
        lstm_feats = self._get_lstm_features(sentence)
        score, tag_seq = self._viterbi_decode(lstm_feats)
        return score, tag_seq

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NER AI Lab 🏷️",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

:root {
    --bg-color: #0b0e14;
    --card-bg: #151921;
    --accent: #00ffa3;
    --text: #e0e6ed;
    --border: #232a35;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: var(--bg-color);
    color: var(--text);
}

.animate-fade {
    animation: fadeIn 0.6s ease-out forwards;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
    transition: all 0.3s ease;
}

.card:hover {
    border-color: var(--accent);
    box-shadow: 0 4px 20px rgba(0, 255, 163, 0.1);
}

[data-testid="stSidebar"] {
    background: #0f1219;
    border-right: 1px solid var(--border);
}

.metric-box {
    text-align: center;
    padding: 15px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.03);
    border-left: 4px solid var(--accent);
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
    font-family: 'JetBrains Mono', monospace;
}

.metric-label {
    font-size: 0.8rem;
    color: #8892b0;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.tag-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    margin: 4px;
    transition: all 0.2s;
}

.tag-pill:hover {
    filter: brightness(1.2);
    transform: scale(1.05);
}

.entity-display {
    background: #1a1f29;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 25px;
    line-height: 2.2;
    font-size: 1.1rem;
    color: #d1d9e6;
}

.section-title {
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent);
    font-size: 1.2rem;
    margin-bottom: 15px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 5px;
}

.stButton > button {
    background: linear-gradient(90deg, #00ffa3 0%, #00d1ff 100%) !important;
    color: #0b0e14 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 12px 28px !important;
    transition: all 0.3s !important;
}

</style>
""", unsafe_allow_html=True)

# ── Tag Colors ───────────────────────────────────────────────────────────────
TAG_COLORS = {
    'geo': ('#1a3a2a', '#00ffa3'),
    'gpe': ('#1a2a3a', '#00d1ff'),
    'per': ('#3a1a2a', '#ff007a'),
    'org': ('#3a2a1a', '#ff9f00'),
    'tim': ('#2a2a1a', '#facc15'),
    'art': ('#2a1a3a', '#bf00ff'),
    'eve': ('#1a2a2a', '#34d399'),
    'nat': ('#3a1a1a', '#ff4d4d'),
    'O':   ('#0b0e14', '#7a8099'),
}

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_vocab():
    try:
        model_path = os.path.join('final_ner_model', 'model.pth')
        metadata_path = os.path.join('final_ner_model', 'metadata.pkl')
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        word_to_ix = metadata['word_to_ix']
        tag_to_ix = metadata['tag_to_ix']
        id_to_tag = metadata['id_to_tag']
        emb_dim = metadata['embedding_dim']
        hid_dim = metadata['hidden_dim']
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BiLSTM_CRF(len(word_to_ix), tag_to_ix, emb_dim, hid_dim).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        return model, word_to_ix, tag_to_ix, id_to_tag, device
    except Exception as e:
        return None, None, None, None, None

@st.cache_data(show_spinner=False)
def load_data(file):
    df = pd.read_csv(file, encoding='latin-1')
    df['Sentence #'] = df['Sentence #'].ffill()
    return df

def mpl_style():
    plt.rcParams.update({
        'figure.facecolor': '#0b0e14', 'axes.facecolor': '#151921',
        'axes.edgecolor': '#232a35', 'axes.labelcolor': '#8892b0',
        'xtick.color': '#8892b0', 'ytick.color': '#8892b0',
        'text.color': '#e0e6ed', 'grid.color': '#232a35',
    })

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="animate-fade">', unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=100)
    st.markdown("# NER AI Lab")
    st.markdown('<p style="color:#8892b0; font-size:0.8rem">Powered by BiLSTM-CRF & GPU</p>', unsafe_allow_html=True)
    st.markdown("---")
    uploaded = st.file_uploader("Upload CSV", type=['csv'])
    st.markdown("---")
    st.markdown("### 🧠 Model Info")
    st.info("Model: BiLSTM-CRF\nDirectory: final_ner_model\nBackend: PyTorch")
    st.markdown('</div>', unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
try:
    if uploaded: df_raw = load_data(uploaded)
    else: df_raw = load_data('data/NER dataset.csv')
    df = df_raw.head(5000)
except:
    st.warning("Please ensure 'data/NER dataset.csv' exists or upload a dataset.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="animate-fade">', unsafe_allow_html=True)
st.title("🏷️ Named Entity Recognition Dashboard")
cols = st.columns(5)
metrics = [
    ("Sentences", f"{df['Sentence #'].nunique():,}", "📊"),
    ("Tokens", f"{len(df):,}", "🔡"),
    ("Entities", f"{(df['Tag'] != 'O').sum():,}", "🏷️"),
    ("Classes", df['Tag'].nunique(), "📂"),
    ("Avg Len", f"{df.groupby('Sentence #')['Word'].count().mean():.1f}", "📏")
]
for i, (label, val, icon) in enumerate(metrics):
    with cols[i]:
        st.markdown(f'<div class="metric-box"><div style="font-size:1.2rem">{icon}</div><div class="metric-value">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Insights", "🧠 Performance", "🔍 Live Inference"])

with tab1:
    mpl_style()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="section-title">Distribution of Entity Tags</p>', unsafe_allow_html=True)
        tag_counts = df['Tag'].value_counts()
        fig, ax = plt.subplots()
        sns.barplot(x=tag_counts.index, y=tag_counts.values, palette='viridis', ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    with c2:
        st.markdown('<p class="section-title">Named Entities breakdown</p>', unsafe_allow_html=True)
        ent = df[df['Tag'].str.startswith('B-')]['Tag'].value_counts()
        fig, ax = plt.subplots()
        sns.barplot(x=ent.values, y=ent.index.str.replace('B-',''), palette='magma', ax=ax)
        st.pyplot(fig)

with tab2:
    st.markdown('<p class="section-title">Architecture: BiLSTM + CRF</p>', unsafe_allow_html=True)
    st.markdown("""
    The model uses a **Bidirectional Long Short-Term Memory** layer to capture context from both directions, 
    followed by a **Conditional Random Field** layer to model tag dependencies.
    """)
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/3b/BiLSTM.png/440px-BiLSTM.png", width=400)

with tab3:
    st.markdown('<p class="section-title">Interactive Neural Tagger</p>', unsafe_allow_html=True)
    model, word_to_ix, tag_to_ix, id_to_tag, device = load_model_and_vocab()
    
    if model is None:
        st.error("Model files not found in 'final_ner_model/'. Please run the notebook cells first.")
    else:
        text = st.text_area("Input Text", "Apple is planning to open a new office in London next Monday with Tim Cook.")
        if st.button("Run Inference"):
            words = text.split()
            inputs = torch.tensor([word_to_ix.get(w, word_to_ix["<UNK>"]) for w in words], dtype=torch.long).to(device)
            with torch.no_grad():
                _, best_path = model(inputs)
            preds = [id_to_tag[idx] for idx in best_path]
            
            html = []
            for w, tag in zip(words, preds):
                if tag != 'O':
                    base_tag = tag.split('-')[-1].lower()
                    bg, fg = TAG_COLORS.get(base_tag, ('#1e2333', '#00ffa3'))
                    html.append(f'<span class="tag-pill" style="background:{bg}; color:{fg}; border:1px solid {fg}44">{w} <small style="opacity:0.6">{base_tag.upper()}</small></span>')
                else:
                    html.append(f'<span style="margin:0 4px; color:#8892b0">{w}</span>')
            st.markdown(f'<div class="entity-display">{" ".join(html)}</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown('<p style="text-align:center; color:#4a5570; font-size:0.7rem">© 2026 NER AI Lab</p>', unsafe_allow_html=True)
