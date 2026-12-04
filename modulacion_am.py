
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import os

# Crear carpeta para guardar las gráficas
os.makedirs("graficas", exist_ok=True)

# 1. Parámetros del sistema
fs = 5000
fm = 5
fc = 100
mu = 0.7
t = np.arange(0, 1, 1/fs)

# 2. Generación de las señales
mensaje = np.sin(2 * np.pi * fm * t)
portadora = np.cos(2 * np.pi * fc * t)

# 3. Modulación en amplitud
am = (1 + mu * mensaje) * portadora

# 4. Simulación de diferentes condiciones

# Señal con ruido
np.random.seed(42)
ruido = np.random.normal(0, 0.3, len(t))
am_ruido = am + ruido

# Señal con atenuación del 60%
am_atenuada = 0.4 * am

# Distorsión por sobremodulación
am_distorsion = (1 + 1.5 * mensaje) * portadora

# 5. Función para graficar señales
def graficar(senal, titulo, archivo):
    plt.figure(figsize=(10, 4))
    plt.plot(t, senal)
    plt.title(titulo)
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.xlim(0, 0.4)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("graficas/" + archivo, dpi=200)
    plt.show()

# 6. Gráficas en el dominio del tiempo
graficar(mensaje, "Señal del mensaje", "01_mensaje.png")

graficar(portadora, "Señal portadora", "02_portadora.png")

graficar(am, "Señal modulada AM", "03_modulacion.png")

graficar(am_ruido, "Señal AM con ruido", "04_ruido.png")

graficar(am_atenuada, "Señal AM atenuada", "05_atenuacion.png")

graficar(am_distorsion, "Señal AM sobremodulada", "06_distorsion.png")

# 7. Análisis en el dominio de la frecuencia
def espectro(senal, titulo, archivo):
    n = len(senal)
    frecuencias = fftfreq(n, 1/fs)
    amplitudes = 2 * np.abs(fft(senal)) / n

    positivos = frecuencias >= 0

    plt.figure(figsize=(10, 4))
    plt.plot(frecuencias[positivos], amplitudes[positivos])
    plt.title(titulo)
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Amplitud")
    plt.xlim(0, 200)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("graficas/" + archivo, dpi=200)
    plt.show()

espectro(am, "Espectro de frecuencia AM", "07_espectro.png")

espectro(am_ruido, "Espectro AM con ruido", "08_espectro_ruido.png")

espectro(am_atenuada, "Espectro AM atenuado", "09_espectro_atenuado.png")

espectro(am_distorsion, "Espectro AM sobremodulado", "10_espectro_distorsion.png")

# 8. Evaluación del desempeño
potencia_senal = np.mean(am ** 2)
potencia_ruido = np.mean(ruido ** 2)

snr = 10 * np.log10(potencia_senal / potencia_ruido)

print("\nRESULTADOS DEL SISTEMA AM")
print("-------------------------")
print("Frecuencia del mensaje:", fm, "Hz")
print("Frecuencia portadora:", fc, "Hz")
print("Índice de modulación:", mu)
print("Ancho de banda:", 2 * fm, "Hz")
print("Atenuación de amplitud: 60%")
print("Relación señal-ruido:", round(snr, 2), "dB")
print("Gráficas guardadas correctamente.")
