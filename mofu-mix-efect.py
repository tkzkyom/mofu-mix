
import streamlit as st
import streamlit.components.v1 as components
import io
import numpy as np
import librosa
import scipy.signal
import soundfile as sf
import matplotlib.pyplot as plt
import librosa.display
import tempfile
import hashlib


def get_active_tracks(param_list):
    """
    mute / solo の状態に基づいて、ミックス対象のトラックを抽出する関数。
    solo が1つ以上あれば solo のみ、それ以外は mute を除外。
    """
    solo_exists = any(p['solo'] for p in param_list)
    active_tracks = []

    for p in param_list:
        if solo_exists:
            if p['solo']:
                active_tracks.append(p)
        else:
            if not p['mute']:
                active_tracks.append(p)

    return active_tracks


# 各帯域のフィルタ設計
def band_filter(y, sr, band, order=4):
    # 指定された帯域（low/mid/high）に対してButterworthフィルタを適用する。
    if band == 'low':
        sos = scipy.signal.butter(order, 200, btype='low', fs=sr, output='sos')
    elif band == 'mid':
        sos = scipy.signal.butter(order, [200, 2000], btype='band', fs=sr, output='sos')
    elif band == 'high':
        sos = scipy.signal.butter(order, 2000, btype='high', fs=sr, output='sos')
    else:
        return y
    return scipy.signal.sosfilt(sos, y)



def db_to_gain(db):
    #dB値をリニアゲインに変換する（10^(dB/20)）
    return 10 ** (db / 20)

def apply_pan(y_mono, pan_mode):
    #モノラル信号 y_mono に対して PAN 処理を行い、ステレオ信号を返す。
    #pan_mode は "L", "C", "R" のいずれか。
    if pan_mode == "L":
        left = y_mono
        right = np.zeros_like(y_mono)
    elif pan_mode == "R":
        left = np.zeros_like(y_mono)
        right = y_mono
    else:  # "C" or fallback
        left = y_mono
        right = y_mono

    return np.stack([left, right], axis=0)

def apply_pan_value(y_mono, pan_val):
    #モノラル信号 y_mono に対して、数値PAN（-1.0:左〜1.0:右）を適用。
    pan_val = np.clip(pan_val, -1.0, 1.0)
    angle = (pan_val + 1) * np.pi / 4  # -1.0〜1.0 → 0〜π/2
    left = y_mono * np.cos(angle)
    right = y_mono * np.sin(angle)
    return np.stack([left, right], axis=0)

#EQ処理
def apply_eq(y, sr, eq_low=0.0, eq_mid=0.0, eq_high=0.0, order=4):
#モノラル信号 y に対して、低・中・高域のEQゲインを適用する。
#各帯域はButterworthフィルタで抽出し、dBゲインで調整。


    # 各帯域抽出＋ゲイン適用
    y_low = band_filter(y, sr, 'low', order) * db_to_gain(eq_low)
    y_mid = band_filter(y, sr, 'mid', order) * db_to_gain(eq_mid)
    y_high = band_filter(y, sr, 'high', order) * db_to_gain(eq_high)

    # 合成
    y_eq = y_low + y_mid + y_high
    return y_eq

# インパルス応答生成（簡易リバーブ用）
def generate_ir(sr, decay=3.0, length_sec=2.0):
    t = np.linspace(0, decay, int(sr * length_sec))
    ir = np.exp(-t) * np.random.normal(0, 0.3, size=t.shape)  # ランダム性を加えると自然な響きに
    return ir / np.max(np.abs(ir))  # 正規化

# リバーブ処理
def apply_reverb(y, sr, mix=0.3):
    ir = generate_ir(sr)
    wet = scipy.signal.fftconvolve(y, ir, mode='full')[:len(y)]
    
    # RMSベースでスケーリング
    rms_y = np.sqrt(np.mean(y**2))
    rms_wet = np.sqrt(np.mean(wet**2))
    wet *= rms_y / (rms_wet + 1e-6)  # ゼロ除算防止

    out = y * (1 - mix) + wet * mix
    return np.clip(out, -1.0, 1.0)

# ディレイ処理
def apply_delay(y, sr, delay_ms=250, feedback=0.3, repeats=3):
    delay_samples = int(sr * delay_ms / 1000)
    out = np.copy(y)
    for i in range(1, repeats + 1):
        gain = feedback ** i
        delayed = np.pad(out * gain, (delay_samples * i, 0))[:len(out)]
        out += delayed
    return out

st.set_page_config(page_title="仮想ミキサー", page_icon="🎚️")

st.title("🎚️ 仮想ミキサー UI")

st.header("ファイルとパラメータ（複数トラック対応）")
uploaded_files = st.file_uploader(
    "音声ファイルをアップロード（複数可）",
    type=["mp3", "wav"],
    accept_multiple_files=True
)
st.markdown("---")
param_list = []
if uploaded_files:
    for key in list(st.session_state.keys()):
        if key.startswith("audio_"):
            del st.session_state[key]
    
    for i, file in enumerate(uploaded_files):
        default_eq_low, default_eq_mid, default_eq_high = 0, 0, 0
        default_pan = 0.0
        default_reverb = 0.3

        with st.expander(f"トラック{i+1} パラメータ", expanded=True):
            track_name = st.text_input(f"トラック名 [Track {i+1}]", value=file.name, key=f"name_{i}")

            st.markdown("**基本設定**")
            # エフェクト追加
            st.markdown("**エフェクト**")
            use_reverb = st.checkbox(f"リバーブを適用 [Track {i+1}]", value=True, key=f"use_reverb_{i}")
            use_delay = st.checkbox(f"ディレイを適用 [Track {i+1}]", value=True, key=f"use_delay_{i}")

            eq_low = st.slider(f"EQ Low (dB) [Track {i+1}]", -12, 12, value=default_eq_low, key=f"low_{i}")
            eq_mid = st.slider(f"EQ Mid (dB) [Track {i+1}]", -12, 12, value=default_eq_mid, key=f"mid_{i}")
            eq_high = st.slider(f"EQ High (dB) [Track {i+1}]", -12, 12, value=default_eq_high, key=f"high_{i}")
            pan_val = st.slider(f"PAN [Track {i+1}]（-1.0:左〜1.0:右）", -1.0, 1.0, value=default_pan, step=0.1, key=f"pan_{i}")
            reverb_mix = st.slider(f"リバーブ強度 [Track {i+1}]", 0.0, 1.0, value=default_reverb, step=0.05, key=f"reverb_{i}", disabled=not use_reverb)
            volume = st.slider(f"音量 (dB) [Track {i+1}]", -20, 20, 0, key=f"vol_{i}", help="音量", format="%d")
            mute = st.checkbox(f"ミュート [Track {i+1}]", key=f"mute_{i}")
            solo = st.checkbox(f"ソロ [Track {i+1}]", key=f"solo_{i}")

            delay_time = st.slider(
                f"ディレイ時間 (ms) [Track {i+1}]",
                50, 1000, 250,
                step=50,
                key=f"delay_time_{i}",
                disabled=not use_delay
            )

            delay_feedback = st.slider(
               f"ディレイ減衰率 [Track {i+1}]",
               0.0, 1.0, 0.3,
               step=0.05,
               key=f"delay_fb_{i}",
               disabled=not use_delay
            )

             # ファイルのバイト列を一度だけ取得
            with st.expander(f"トラック{i+1} パラメータ", expanded=True):

                file_bytes = file.read()
                file_hash = hashlib.md5(file_bytes).hexdigest()
                cache_key = f"audio_{i}_{file.name}_{file_hash}"

                if cache_key not in st.session_state:
                    try:
                        y, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=True)
                    except Exception as e:
                        st.error(f"音声ファイルの読み込みに失敗しました: {e}")
                        continue

                    st.session_state[cache_key] = (y, sr)
                else:
                    y, sr = st.session_state[cache_key]

                param_list.append({
                    'name': track_name,
                    'file_bytes': file_bytes,
                    'volume': volume,
                    'pan': pan_val,
                    'eq_low': eq_low,
                    'eq_mid': eq_mid,
                    'eq_high': eq_high,
                    'reverb_mix': reverb_mix,
                    'delay_time': delay_time,
                    'delay_feedback': delay_feedback,
                    'use_reverb': use_reverb,
                    'use_delay': use_delay,
                    'mute': mute,
                    'solo': solo,
                    'y': y,
                    'sr': sr
                })

                # 波形・スペクトログラムはボタンで表示
                if st.button(f"波形・スペクトログラムを表示 [Track {i+1}]", key=f"show_{i}"):
                    st.markdown(f"**トラック{i+1} 波形**")
                    fig, ax = plt.subplots(figsize=(5, 2))
                    librosa.display.waveshow(y, sr=sr, ax=ax)
                    ax.set_xlabel("Time (s)")
                    ax.set_ylabel("Amplitude")
                    st.pyplot(fig)

                    st.markdown(f"**トラック{i+1} スペクトログラム**")
                    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
                    fig2, ax2 = plt.subplots(figsize=(5, 2))
                    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax2)
                    fig2.colorbar(img, ax=ax2, format="%+2.0f dB")
                    ax2.set_title("Spectrogram (dB)")
                    st.pyplot(fig2)

if 'param_list' not in locals() or not param_list:
    st.info("音声ファイルをアップロードしてください（複数可）。")
else:
    
    st.markdown("---")
    st.success("音声ファイルの読み込みが完了しました。各トラックのパラメータを設定して『🎧 ミックスを実行する』ボタンを押してください。")
    if st.button("🎧 ミックスを実行する"):
        y_mix = None
        sr_mix = None

        try:
            progress_bar = st.progress(0)
            status_text = st.empty()

            with st.spinner("🎵 ミックスを実行です…しばらくお待ちください"):
                status_text.text("ステップ1: 音源ファイルを読み込み中…")
                progress_bar.progress(5)  # ステップ1: ファイル読み込み開始

                active_tracks = get_active_tracks(param_list)

                for idx, params in enumerate(active_tracks):
                    y = params['y']
                    sr = params['sr']
                    if sr_mix is None:
                        sr_mix = sr
                    elif sr != sr_mix:
                        y = librosa.resample(y, orig_sr=sr, target_sr=sr_mix)

                    y_eq = apply_eq(
                        y,
                        sr_mix,
                        eq_low=params['eq_low'],
                        eq_mid=params['eq_mid'],
                        eq_high=params['eq_high']
                    )

                    # 音量ゲイン適用
                    status_text.text("ステップ2: 音量ゲイン適用中…")
                    progress_bar.progress(10 + int(30 * (idx / len(active_tracks))))  # ステップ2: 音量ゲイン適用
                    y_eq *= db_to_gain(params['volume'])

                    #エフェクト適用 ON/OFF チェック
                    # リバーブ
                    status_text.text("ステップ3: エフェクト適用中…")
                    progress_bar.progress(20 + int(30 * (idx / len(active_tracks))))  # ステップ3: エフェクト適用
                    if params['use_reverb']:
                        y_reverb = apply_reverb(y_eq, sr_mix, mix=params['reverb_mix'])
                    else:
                        y_reverb = y_eq

                    # ディレイ
                    status_text.text("ステップ4: エフェクト適用中…")
                    progress_bar.progress(30 + int(30 * (idx / len(active_tracks))))  # ステップ4: エフェクト適用
                    if params['use_delay']:
                        y_effected = apply_delay(y_reverb, sr_mix,
                            delay_ms=params['delay_time'],
                            feedback=params['delay_feedback'])
                    else:
                        y_effected = y_reverb
            
                    # PAN処理
                    # L/C/R方式
                    #y_stereo = apply_pan(y_eq, params['pan'])
                    # 数値PAN方式（UIで float 値を受け取る場合）
                    # pan_val = float(params['pan'])  # -1.0〜1.0
                    status_text.text("ステップ5: PAN処理中…")
                    progress_bar.progress(40 + int(30 * (idx / len(active_tracks))))  # ステップ5: PAN処理
                    y_stereo = apply_pan_value(y_effected, params['pan'])
            
                    # ミックス
                    status_text.text("ステップ6: ミックス中…")
                    progress_bar.progress(60 + int(30 * (idx / len(active_tracks))))
                    if y_mix is None:
                        y_mix = y_stereo
                    else:
                        # 長さを揃える
                        min_len = min(y_mix.shape[1], y_stereo.shape[1])
                        y_mix = y_mix[:, :min_len] + y_stereo[:, :min_len]

                # クリップ
                status_text.text("ステップ7: クリッピング処理中…")
                progress_bar.progress(95)  # ステップ7: クリッピング処理
                y_mix = np.clip(y_mix, -1.0, 1.0)
                y_mix_int16 = (y_mix * 32767).astype(np.int16)

                # wavファイルとして一時保存
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as out_audio:
                    sf.write(out_audio.name, y_mix_int16.T, sr_mix, subtype='PCM_16')
                    out_path = out_audio.name
        
                st.subheader("▶️ ミックス後の音声")
                st.audio(out_path, format="audio/wav")
                with open(out_path, "rb") as f:
                    st.download_button("ミックス後の音声をダウンロード", f, file_name="mixed.wav")
                progress_bar.progress(100)  # ミックス完了
                status_text.text("ミックス完了しました")
                st.success(f"{len(active_tracks)}トラックのミックスが完了しました！")
                for track in active_tracks:
                    st.write(f"✅ {track['name']} をミックスに使用しました")

        except Exception as e:
            st.error(f"ミックス処理中にエラーが発生しました: {e}")
            progress_bar.progress(100)
            status_text.text("エラーが発生しました")
            st.error(f"ミックス処理中に問題が発生しました: {e}")
        finally:
            progress_bar.empty()
            status_text.empty()