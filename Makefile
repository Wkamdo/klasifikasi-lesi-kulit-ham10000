.PHONY: test verifikasi agregat angka piksel animasi

test: verifikasi agregat angka piksel animasi   ## semua pemeriksaan repo (stdlib saja, tanpa instalasi)

verifikasi:            ## hitung ulang metrik 45 run dari label prediksi (harus 45/45)
	python3 skrip/verifikasi_metrik.py

agregat:               ## reproduksi tabel agregat (Bab IV) dari hasil.json
	python3 skrip/ringkas_hasil.py

angka:                 ## cek angka yang digambar di animasi == hitungan ulang dari prediksi mentah
	python3 skrip/verifikasi_angka_figur.py

piksel:                ## cek posisi titik di gambar == nilai tiap run (piksel)
	python3 skrip/verifikasi_piksel_figur.py

animasi:               ## regenerate figur/animasi_hasil.gif + .mp4 dari hasil.json (deterministik)
	python3 skrip/buat_animasi.py
