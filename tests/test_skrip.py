"""Uji unit untuk fungsi murni skrip di repo ini.

Yang diuji hanya logika yang bisa salah tanpa terlihat: perhitungan macro F1 dan
pemetaan nilai->piksel pada figur. Pemeriksaan menyeluruh (angka 45 run, posisi
titik di gambar, aturan gerak SVG) ada di skrip/verifikasi_*.py dan dijalankan
lewat `make test`.

Jalankan:  python3 -m unittest discover -v
"""
import importlib.util
import math
import os
import sys
import unittest

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def muat(nama, berkas):
    spec = importlib.util.spec_from_file_location(nama, os.path.join(AKAR, "skrip", berkas))
    modul = importlib.util.module_from_spec(spec)
    sys.modules[nama] = modul
    spec.loader.exec_module(modul)
    return modul


vm = muat("vm", "verifikasi_metrik.py")
svg_mod = muat("svg_mod", "buat_figur_svg.py")
sv = muat("sv", "verifikasi_svg.py")


class UjiMacroF1(unittest.TestCase):
    def test_sempurna(self):
        self.assertEqual(vm.macro_f1([0, 1, 2], [0, 1, 2], 3), 1.0)

    def test_kasus_diketahui(self):
        # kelas0 P1 R,5 F,667 · kelas1 P1 R,667 F,8 · kelas2 P1 R1 F1 -> rata 0,8222
        nilai = vm.macro_f1([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], 3)
        self.assertAlmostEqual(nilai, 0.8222222222222222, places=12)

    def test_diam_tepat_prediksi(self):
        # prediksi semuanya kelas 0: dua kelas lain F1 = 0
        self.assertAlmostEqual(vm.macro_f1([0, 0, 1], [0, 0, 0], 3), 0.8 / 3, places=12)

    def test_implementasi_sepakat(self):
        y, p = [0, 1, 1, 2, 2, 0], [0, 1, 2, 2, 0, 0]
        self.assertAlmostEqual(vm.macro_f1(y, p, 3), sv.macro_f1(y, p, 3), places=12)


class UjiGeometriFigur(unittest.TestCase):
    def test_bolak_balik(self):
        for nilai in (0.55, 0.6135, 0.6768, 0.72):
            y = svg_mod.y_dari(nilai)
            balik = svg_mod.Y0 + (svg_mod.BAWAH - y) / (svg_mod.BAWAH - svg_mod.ATAS) * (
                svg_mod.Y1 - svg_mod.Y0)
            self.assertAlmostEqual(balik, nilai, places=12)

    def test_nilai_tinggi_berada_di_atas(self):
        self.assertLess(svg_mod.y_dari(0.70), svg_mod.y_dari(0.60))

    def test_batas_plot(self):
        self.assertAlmostEqual(svg_mod.y_dari(svg_mod.Y0), svg_mod.BAWAH, places=9)
        self.assertAlmostEqual(svg_mod.y_dari(svg_mod.Y1), svg_mod.ATAS, places=9)

    def test_margin_simetris(self):
        # panel pindah ke bawah: yang menjaga kerapian sekarang margin kiri = kanan
        self.assertEqual(svg_mod.KIRI, svg_mod.W - svg_mod.KANAN)

    def test_baris_bawah_tidak_sesak(self):
        self.assertGreater(svg_mod.SKEN_Y, svg_mod.BAWAH + 20)
        self.assertGreater(svg_mod.SD_Y, svg_mod.SKEN_Y + 16)
        self.assertGreater(svg_mod.BARIS_Y - 38, svg_mod.SD_Y + 30)
        self.assertGreater(svg_mod.FOOTER_Y, svg_mod.BARIS_Y + 56)
        self.assertLess(svg_mod.FOOTER_Y, svg_mod.H - 20)

    def test_titik_tetap_di_kolom(self):
        slot = (svg_mod.KANAN - svg_mod.KIRI) / 5
        geser = slot * 0.44 * 0.10 * 4 + 4.6          # sebaran terjauh + radius
        self.assertLess(geser, slot / 2)

    def test_durasi_animasi_masuk_akal(self):
        self.assertTrue(15 <= svg_mod.DURASI <= 30, f"durasi {svg_mod.DURASI} s di luar rentang")


if __name__ == "__main__":
    unittest.main(verbosity=2)
