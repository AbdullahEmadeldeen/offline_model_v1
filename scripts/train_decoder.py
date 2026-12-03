"""Legacy decoder is incompatible with the v1.2 five-field schema."""
if __name__ == "__main__":
    raise SystemExit("v1.2 is encoder-only. Use scripts/train_encoder.py after data validation.")
