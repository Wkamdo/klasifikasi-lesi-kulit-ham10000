.PHONY: test unit verifikasi agregat angka piksel svg animasi

test: unit verifikasi agregat angka piksel svg animasi   ## semua pemeriksaan repo

unit:                  ## uji unit fungsi murni (macro F1, geometri figur)
	python3 -m unittest discover

verifikasi:            ## hitung ulang metrik 45 run dari label prediksi (harus 45/45)
	python3 skrip/verifikasi_metrik.py

agregat:               ## reproduksi tabel agregat (Bab IV) dari hasil.json
	python3 skrip/ringkas_hasil.py

angka:                 ## cek angka yang digambar di animasi == hitungan ulang dari prediksi mentah
	python3 skrip/verifikasi_angka_figur.py

piksel:                ## cek posisi titik di gambar == nilai tiap run (piksel)
	python3 skrip/verifikasi_piksel_figur.py

svg:                   ## cek figur SVG: angka, posisi titik, dan aturan geraknya
	python3 skrip/verifikasi_svg.py

animasi:               ## regenerate figur/animasi_hasil.gif + .mp4 dari hasil.json (deterministik)
	python3 skrip/buat_animasi.py
	python3 skrip/buat_figur_svg.py
