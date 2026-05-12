import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# Basic functions for BPSK modulation, AWGN channel, and BER
# -------------------------------------------------------------

def bpsk_modulate(bits):
    """Map binary bits {0,1} to BPSK symbols {-1,+1}."""
    return 2 * bits - 1


def bpsk_demodulate(symbols):
    """Decode BPSK symbols back to bits using sign detection."""
    return (symbols.real >= 0).astype(np.int32)


def add_awgn_noise(signal, snr_db):
    """Add AWGN noise to the signal with given SNR in dB."""
    snr_linear = 10 ** (snr_db / 10)
    power_signal = np.mean(np.abs(signal) ** 2)
    noise_variance = power_signal / snr_linear
    noise_std = np.sqrt(noise_variance / 2)
    noise = noise_std * (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape))
    return signal + noise


def calculate_ber(tx_bits, rx_bits):
    """Calculate bit error rate between transmitted and received bits."""
    errors = np.sum(tx_bits != rx_bits)
    return errors / tx_bits.size

# -------------------------------------------------------------
# MIMO simulation helper functions
# -------------------------------------------------------------

def simulate_siso(bits, snr_db):
    """Simulate SISO transmission for one SNR point."""
    symbols = bpsk_modulate(bits)
    rx_signal = add_awgn_noise(symbols, snr_db)
    rx_bits = bpsk_demodulate(rx_signal)
    return calculate_ber(bits, rx_bits)


def simulate_mimo(bits, n_tx, n_rx, snr_db):
    """Simulate a MIMO system using Zero-Forcing detection."""
    n_symbols = bits.shape[0]
    # Reshape bits into a matrix with one BPSK symbol per transmit antenna per time slot.
    bit_matrix = bits.reshape(n_symbols // n_tx, n_tx)
    tx_symbols = bpsk_modulate(bit_matrix)

    # Generate Rayleigh fading channel for each symbol vector.
    # H shape: (n_rx, n_tx, n_time)
    n_time = tx_symbols.shape[0]
    H = (np.random.randn(n_rx, n_tx, n_time) + 1j * np.random.randn(n_rx, n_tx, n_time)) / np.sqrt(2)

    rx_signal = np.zeros((n_time, n_rx), dtype=np.complex128)
    for t in range(n_time):
        rx_signal[t] = H[:, :, t] @ tx_symbols[t]

    rx_signal = add_awgn_noise(rx_signal, snr_db)

    # Zero-Forcing detection: x_hat = (H^H H)^{-1} H^H y
    recovered = np.zeros_like(tx_symbols, dtype=np.complex128)
    for t in range(n_time):
        h_t = H[:, :, t]
        pseudo_inv = np.linalg.pinv(h_t)
        recovered[t] = pseudo_inv @ rx_signal[t]

    rx_bits = bpsk_demodulate(recovered.real.flatten())
    return calculate_ber(bits, rx_bits)

# -------------------------------------------------------------
# Main simulation routine
# -------------------------------------------------------------

def main():
    np.random.seed(0)

    n_bits = 200_000
    bits = np.random.randint(0, 2, size=n_bits)
    snr_range = np.arange(0, 16, 2)

    ber_siso = []
    ber_mimo_2x2 = []
    ber_mimo_4x4 = []

    for snr_db in snr_range:
        print(f"Simulating SNR = {snr_db} dB")
        ber_siso.append(simulate_siso(bits, snr_db))

        # For 2x2 and 4x4 MIMO, the number of bits must be divisible by n_tx.
        bits_2x2 = bits[: (n_bits // 2) * 2]
        bits_4x4 = bits[: (n_bits // 4) * 4]
        ber_mimo_2x2.append(simulate_mimo(bits_2x2, 2, 2, snr_db))
        ber_mimo_4x4.append(simulate_mimo(bits_4x4, 4, 4, snr_db))

    plt.figure(figsize=(8, 5))
    plt.semilogy(snr_range, ber_siso, 'o-', label='SISO')
    plt.semilogy(snr_range, ber_mimo_2x2, 's-', label='2x2 MIMO')
    plt.semilogy(snr_range, ber_mimo_4x4, 'd-', label='4x4 MIMO')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Bit Error Rate (BER)')
    plt.title('BER vs SNR for BPSK in SISO and MIMO Systems')
    plt.legend()
    plt.tight_layout()
    plt.savefig('ber_vs_snr.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()
