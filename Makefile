.PHONY: test verifikasi agregat animasi

test: verifikasi agregat animasi   ## semua pemeriksaan repo (stdlib saja, tanpa instalasi)

verifikasi:            ## hitung ulang metrik 45 run dari label prediksi (harus 45/45)
	python3 skrip/verifikasi_metrik.py

agregat:               ## reproduksi tabel agregat (Bab IV) dari hasil.json
	python3 skrip/ringkas_hasil.py

animasi:               ## regenerate figur/animasi_hasil.gif dari hasil.json (deterministik)
	python3 skrip/buat_animasi.py
