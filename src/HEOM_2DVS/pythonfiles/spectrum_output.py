import os
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def load_complex_dataset(d):
    """
    HDF5の構造化複素数 dtype=[('real'), ('imag')] を numpy.complex128 に変換する
    """
    if np.issubdtype(d.dtype, np.complexfloating):
        return d
    return d["real"] + 1j * d["imag"]


def export_time_domain_1D(directory, normalize=True, plot=True,
                          save_png=True, save_eps=False, mode="real"):
    fname = "1D_Time_Domain.h5"
    filepath = os.path.join(directory, fname)

    with h5py.File(filepath, "r") as f:
        R_raw = f["R"][:]
        R = load_complex_dataset(R_raw)
        t = np.array(f["t"][:])
        interval = f.attrs["interval"]

    # --- normalization ---
    if normalize:
        maxval = np.max(np.abs(R))
        if maxval > 0:
            R = R / maxval

    # --- Plot ---
    if plot or save_png or save_eps:
        plt.figure()

        if mode == "real":
            plt.plot(t, R.real, label="Real")
        elif mode == "imag":
            plt.plot(t, R.imag, label="Imag")
        elif mode == "abs":
            plt.plot(t, np.abs(R), label="|R|")
        elif mode == "both":
            plt.plot(t, R.real, label="Real")
            plt.plot(t, R.imag, label="Imag")

        plt.xlabel("Time (s)")
        plt.ylabel("R(t)")
        plt.title("1D Time-Domain Response")
        plt.legend()
        plt.grid(True)
        plt.xlim(0, max(t))

        # --- Output directory ---
        output_dir = os.path.join(directory, "plots")
        os.makedirs(output_dir, exist_ok=True)

        # --- PNG save ---
        if save_png:
            save_path = os.path.join(output_dir, f"1D_Time_Domain_{mode}.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"🖼 Saved PNG: {save_path}")

        # --- EPS save ---
        if save_eps:
            save_path = os.path.join(output_dir, f"1D_Time_Domain_{mode}.eps")
            plt.savefig(save_path, format="eps", dpi=300, bbox_inches='tight')
            print(f"📄 Saved EPS: {save_path}")

        if plot:
            plt.show()
        else:
            plt.close()

    return t, R



def export_freq_domain_1D(directory, normalize=False,
                          plot=True, save_png=True, save_eps=False,positive_only=True,
                          fft="ifft",mode="abs"):
    fname = "1D_Time_Domain.h5"
    filepath = os.path.join(directory, fname)

    with h5py.File(filepath, "r") as f:
        R_raw = f["R"][:]
        R = load_complex_dataset(R_raw)
        interval = f.attrs["interval"]

    # --- FFT ---
    if fft == "fft":
        fft_vals = np.fft.fft(R)
    elif fft == "ifft":
        fft_vals = np.fft.ifft(R)
    else:
        print(f"⚠ Argument fft contains invalid :string = {fft} has contained.")
        return


    freqs = np.fft.fftfreq(len(R), d=interval)

    
    # Hz → cm⁻¹
    c_cm_s = 2.99792458e10
    freq_cm = freqs / c_cm_s

    if positive_only == True:
        # positive only
        mask = freq_cm > 0
        freq_cm = freq_cm[mask]
        fft_vals = fft_vals[mask]
    if positive_only == False:
        #Full
        fft_vals = np.fft.fftshift(fft_vals)
        freq_cm = np.fft.fftshift(freq_cm)



    # --- normalize ---
    if normalize:
        maxval = np.max(np.abs(fft_vals))
        if maxval > 0:
            fft_vals = fft_vals / maxval


    # --- Plot ---
    if plot or save_png or save_eps:
        plt.figure()

        if mode == "real":
            plt.plot(freq_cm, fft_vals.real, label="Real")
        elif mode == "imag":
            plt.plot(freq_cm, fft_vals.imag, label="Imag")
        elif mode == "abs":
            plt.plot(freq_cm, np.abs(fft_vals), label="|FFT|")

        plt.xlabel("Wavenumber (cm$^{-1}$)")
        plt.ylabel("Intensity (a.u.)")
        plt.title("1D Fourier Transform Spectrum")
        plt.legend()
        #plt.grid(True)
        plt.xlim(min(freq_cm), max(freq_cm))

        # --- Output directory ---
        output_dir = os.path.join(directory, "plots")
        os.makedirs(output_dir, exist_ok=True)

        # --- PNG save ---
        if save_png:
            save_path = os.path.join(output_dir, f"1D_Frequency_Domain_{mode}.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"🖼 Saved PNG: {save_path}")

        # --- EPS save ---
        if save_eps:
            save_path = os.path.join(output_dir, f"1D_Frequency_Domain_{mode}.eps")
            plt.savefig(save_path, format="eps", dpi=300, bbox_inches='tight')
            print(f"📄 Saved EPS: {save_path}")

        if plot:
            plt.show()
        else:
            plt.close()

    return freq_cm, fft_vals

def symmetric_colormap(levels):
    L = levels * 3
    aa = 2.0 / (L - 1)

    cmap_arr = np.ones((L, 3), dtype=float)
    mid = L // 2

    for l in range(L):
        if l <= mid:
            # 黄色 → 白
            cmap_arr[l, 0] = l * aa
            cmap_arr[l, 1] = l * aa
            cmap_arr[l, 2] = 1.0
        else:
            # 白 → 青
            cmap_arr[l, 0] = 1.0
            cmap_arr[l, 1] = (L - 1 - l) * aa
            cmap_arr[l, 2] = (L - 1 - l) * aa

    return ListedColormap(cmap_arr)



def enhance_weak_regions(A, SN_cut=0.05, weak_boost=1.0):
    """
    A は （実数行列）
    SN_cut でノイズ除去し weak_boost で弱い領域を強調する
    """
    A = np.copy(A)

    # --- Normalize ---
    maxval = np.max(np.abs(A))
    if maxval > 0:
        A = A / maxval

    # --- SN cut ---
    A[np.abs(A) < SN_cut] = 0.0

    # --- weak region enhancement ---
    #   0〜weak_boost の領域を強調（1.0 に押し上げる）
    if weak_boost > 0:
        if weak_boost > 1.0:
            weak_boost = 1.0

        mask = (abs(A) >= weak_boost)
        A[mask] = 1.0*np.sign(A[mask])


        mask = (abs(A) < weak_boost)
        A[mask] *=1.0/weak_boost

    return A



def export_time_domain_2D(directory, plot=True, save_png=True, save_eps=False,
                           mode="abs", SN_cut=0.05, weak_boost=1.0, NegaPosiFlip=False,
                           Levels=31):

    filepath = os.path.join(directory, "2D_Time_Domain.h5")

    with h5py.File(filepath, "r") as f:
        R = load_complex_dataset(f["R"][:])
        t1 = np.array(f["t1"][:])
        t3 = np.array(f["t3"][:])

    # component
    if mode == "abs":
        A = np.abs(R)
    elif mode == "real":
        A = R.real
    elif mode == "imag":
        A = R.imag

    if NegaPosiFlip == True:
        A=-A

    # enhancement（符号保持版）
    A2 = enhance_weak_regions(A, SN_cut=SN_cut, weak_boost=weak_boost)

    # symmetric levels
    levels = np.linspace(-1, 1, Levels)

    # symmetric color map
    cmap = symmetric_colormap(Levels)

    X, Y = np.meshgrid(t1, t3)

    # Plot
    if plot or save_png or save_eps:
        plt.figure(figsize=(7,5))
        cf = plt.contourf(X, Y, A2, levels=levels, cmap=cmap)
        #plt.contour(X, Y, A2, levels=levels, colors="black", linewidths=0.4,linestyles="solid")
        plt.colorbar(cf)
        plt.xlabel("t₁ (s)")
        plt.ylabel("t₃ (s)")
        plt.title(f"2D Time-domain ({mode})")
        plt.tight_layout()

        out_dir = os.path.join(directory, "plots")
        os.makedirs(out_dir, exist_ok=True)

        if save_png:
            plt.savefig(os.path.join(out_dir, f"2D_Time_{1.0/weak_boost:.2f}times_{mode}.png"),
                        dpi=300, bbox_inches='tight')

        if save_eps:
            plt.savefig(os.path.join(out_dir, f"2D_Time_{1.0/weak_boost:.2f}times_{mode}.eps"),
                        format="eps", dpi=300, bbox_inches='tight')

        if plot:
            plt.show()
        else:
            plt.close()

    return t1, t3, A2


def export_freq_domain_2D(directory, plot=True, save_png=True, save_eps=False,
                          fft="ifft",mode="abs", SN_cut=0.05, weak_boost=1.0, NegaPosiFlip=False,
                          Levels=31):

    filepath = os.path.join(directory, "2D_Time_Domain.h5")

    with h5py.File(filepath, "r") as f:
        R = load_complex_dataset(f["R"][:])
        dt1 = f.attrs["interval1"]
        dt3 = f.attrs["interval2"]
        t1 = np.array(f["t1"][:])
        t3 = np.array(f["t3"][:])


    if fft == "fft":
        F = np.fft.fft2(R)
    elif fft == "ifft":
        F = np.fft.ifft2(R)
    else:
        print(f"⚠ Argument fft contains invalid :string = {fft} has contained.")
        return
    
    w1 = np.fft.fftfreq(len(t1), d=dt1)
    w3 = np.fft.fftfreq(len(t3), d=dt3)

    c = 2.99792458e10
    w1_cm, w3_cm = w1/c, w3/c

    # positive only
    # m1 = w1_cm > 0
    m1 = w1_cm > 0
    m3 = w3_cm > 0

    F = F[m1][:, m3]
    w1_cm = w1_cm[m1]
    w3_cm = w3_cm[m3]

    # component
    if mode == "abs":
        A = np.abs(F)
    elif mode == "real":
        A = F.real
    elif mode == "imag":
        A = F.imag

    if NegaPosiFlip == True:
        A=-A

    A2 = enhance_weak_regions(A, SN_cut=SN_cut, weak_boost=weak_boost)

    levels = np.linspace(-1, 1, Levels)
    cmap = symmetric_colormap(Levels)

    X, Y = np.meshgrid(w1_cm, w3_cm)

    # Plot
    if plot or save_png or save_eps:
        plt.figure(figsize=(7,5))
        cf = plt.contourf(X, Y, A2.T, levels=levels, cmap=cmap)
        #plt.contour(X, Y, A2.T, levels=levels, colors="black", linewidths=0.4,linestyles="solid")
        plt.colorbar(cf)
        plt.xlabel("ω₁ (cm⁻¹)")
        plt.ylabel("ω₃ (cm⁻¹)")
        
        plt.title(f"2D FFT Spectrum ({mode})")
        plt.tight_layout()
        out_dir = os.path.join(directory, "plots")
        os.makedirs(out_dir, exist_ok=True)

        if save_png:
            plt.savefig(os.path.join(out_dir, f"2D_Freq_{1.0/weak_boost:.2f}times_{mode}.png"),
                        dpi=300, bbox_inches='tight')

        if save_eps:
            plt.savefig(os.path.join(out_dir, f"2D_Freq_{1.0/weak_boost:.2f}times_{mode}.eps"),
                        format="eps", dpi=300, bbox_inches='tight')

        if plot:
            plt.show()
        else:
            plt.close()

    return w1_cm, w3_cm, A2



def export_time_domain_3D_slice(directory,
                                SN_cut=0.05,
                                weak_boost=1.0,
                                save_png=True,
                                save_eps=False,
                                plot=False,
                                NegaPosiFlip=False,
                                Levels=31,
                                mode="abs"):

    file_list = sorted(glob.glob(os.path.join(directory, "3D_Slice_t2_*.h5")))

    if len(file_list) == 0:
        print("⚠ No 3D slice files found.")
        return

    results = {}

    for path in file_list:
        with h5py.File(path, "r") as f:
            R = load_complex_dataset(f["R"][:])
            t1 = np.array(f["t1"][:])
            t3 = np.array(f["t3"][:])
            t2_wait = f.attrs["t2_wait_sec"]
            t2_wait_value   = f.attrs["t2_wait_value"]
            t2_wait_unit    = f.attrs["t2_wait_unit"]

        if isinstance(t2_wait_unit, bytes):
            t2_wait_unit = t2_wait_unit.decode("utf-8")

        if mode == "abs":
            A = np.abs(R)
        elif mode == "real":
            A = R.real
        elif mode == "imag":
            A = R.imag

        if NegaPosiFlip == True:
            A=-A

        A2 = enhance_weak_regions(A, SN_cut=SN_cut, weak_boost=weak_boost)

        levels = np.linspace(-1, 1, Levels)
        cmap = symmetric_colormap(Levels)

        X, Y = np.meshgrid(t1, t3)


        out_dir = os.path.join(directory, "plots", f"t2_{t2_wait:.6f}".replace(".","p"))
        os.makedirs(out_dir, exist_ok=True)

        if plot or save_png or save_eps:
            plt.figure(figsize=(7,5))
            cf = plt.contourf(X, Y, A2, levels=levels, cmap=cmap)
            #plt.contour(X, Y, A2, levels=levels, colors="black", linewidths=0.4,linestyles="solid")
            plt.colorbar(cf)
            plt.xlabel("t₁")
            plt.ylabel("t₃")
            plt.title(f"3D Slice Time-domain (t₂={t2_wait_value}{t2_wait_unit})")
            plt.tight_layout()

            if save_png:
                plt.savefig(os.path.join(out_dir, f"3D_Slice_TimeDomain{mode}{1.0/weak_boost:.2f}times_{t2_wait_value}{t2_wait_unit}.png"),
                            dpi=300, bbox_inches='tight')

            if save_eps:
                plt.savefig(os.path.join(out_dir, f"3D_Slice_TimeDomain{mode}{1.0/weak_boost:.2f}times_{t2_wait_value}{t2_wait_unit}.eps"),
                            format="eps", dpi=300, bbox_inches='tight')

            if plot:
                plt.show()
            else:
                plt.close()

        results[t2_wait] = (t1, t3, A2)

    return results



def export_freq_domain_3D_slice(directory,
                                omega_1_min=None,
                                omega_1_max=None,
                                omega_3_min=None,
                                omega_3_max=None,
                                SN_cut=0.05,
                                weak_boost=1.0,
                                save_png=True,
                                save_eps=False,
                                plot=False,
                                Correlation=True,
                                NegaPosiFlip=False,
                                Levels=31,
                                fft="ifft",
                                mode="abs"):

    file_list = sorted(glob.glob(os.path.join(directory, "3D_Slice_t2_*.h5")))
    if len(file_list) == 0:
        print("⚠ No 3D slice files found.")
        return

    results = {}
    c = 2.99792458e10

    for path in file_list:
        with h5py.File(path, "r") as f:
            R = load_complex_dataset(f["R"][:])
            t1 = np.array(f["t1"][:])
            t3 = np.array(f["t3"][:])
            dt1 = f.attrs["interval1"]
            dt3 = f.attrs["interval2"]
            t2_wait = f.attrs["t2_wait_sec"]
            t2_wait_value   = f.attrs["t2_wait_value"]
            t2_wait_unit    = f.attrs["t2_wait_unit"]

        if isinstance(t2_wait_unit, bytes):
            t2_wait_unit = t2_wait_unit.decode("utf-8")

        # --- FFT ---
        if fft == "fft":
            F_full = np.fft.fft2(R)
        elif fft == "ifft":
            F_full = np.fft.ifft2(R)
        else:
            print(f"⚠ Argument fft contains invalid :string = {fft} has contained.")
            return
       

        # 周波数軸（wavenumber）
        w1_full = np.fft.fftfreq(len(t1), d=dt1) / c
        w3_full = np.fft.fftfreq(len(t3), d=dt3) / c

        m1_nyq = (np.abs(w1_full) == np.max(np.abs(w1_full)))

        # 正領域と負領域
        m1_pos = (w1_full > 0)
        m1_neg = (w1_full < 0) & (~m1_nyq)
        m3_pos = (w3_full > 0)

        # 正領域スペクトル
        F_pos = F_full[m1_pos][:, m3_pos]

        w1_pos = w1_full[m1_pos]
        w1_neg = w1_full[m1_neg]
        F_neg = F_full[m1_neg][:, m3_pos][::-1, :]

        # 相関加算
        if Correlation:
            F_pos += F_neg

        # 周波数軸
        w1 = w1_pos
        w3 = w3_full[m3_pos]

        # --- デフォルト範囲：None の場合はフル範囲 ---
        if omega_1_min is None:
            omega_1_min = w1.min()
        if omega_1_max is None:
            omega_1_max = w1.max()
        if omega_3_min is None:
            omega_3_min = w3.min()
        if omega_3_max is None:
            omega_3_max = w3.max()

        # --- マスク適用 ---
        m1 = (w1 >= omega_1_min) & (w1 <= omega_1_max)
        m3 = (w3 >= omega_3_min) & (w3 <= omega_3_max)

        # 軸をトリミング
        w1 = w1[m1]
        w3 = w3[m3]

        # スペクトル F_pos を同じマスクでトリミング
        F = F_pos[m1][:, m3]

        # --- 表示モード ---
        if mode == "abs":
            A = np.abs(F)
        elif mode == "real":
            A = F.real
        elif mode == "imag":
            A = F.imag
        else:
            raise ValueError("mode must be 'abs', 'real', or 'imag'")
        
        if NegaPosiFlip == True:
            A=-A

        # 弱信号強調
        A2 = enhance_weak_regions(A, SN_cut=SN_cut, weak_boost=weak_boost)

        levels = np.linspace(-1, 1, Levels)
        cmap = symmetric_colormap(Levels)

        # meshgrid
        X, Y = np.meshgrid(w1, w3)

        # 保存先ディレクトリ
        out_dir = os.path.join(directory, "plots", f"t2_{t2_wait:.6f}".replace(".", "p"))
        os.makedirs(out_dir, exist_ok=True)

        # --- 描画 ---
        if plot or save_png or save_eps:
            plt.figure(figsize=(7,5))
            cf = plt.contourf(X, Y, A2.T, levels=levels, cmap=cmap)
            #plt.contour(X, Y, A2.T, levels=levels, colors="black", linewidths=0.4,linestyles="solid")
            plt.colorbar(cf)
            plt.xlabel("ω₁ (cm⁻¹)")
            plt.ylabel("ω₃ (cm⁻¹)")
            plt.title(f"3D Slice FFT (t₂={t2_wait_value}{t2_wait_unit})")
            #plt.grid(True, which="both", linestyle="--", linewidth=1.0)
            plt.tight_layout()

            fname_base = f"3D_Slice_FreqDomain{mode}{1.0/weak_boost:.2f}times_{t2_wait_value}{t2_wait_unit}"

            if save_png:
                plt.savefig(os.path.join(out_dir, fname_base + ".png"),
                            dpi=300, bbox_inches='tight')

            if save_eps:
                plt.savefig(os.path.join(out_dir, fname_base + ".eps"),
                            format="eps", dpi=300, bbox_inches='tight')

            if plot:
                plt.show()
            else:
                plt.close()

        results[t2_wait] = (w1, w3, A2)

    return results
