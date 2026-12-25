"""
app.py - UPIShield Fraud Detection System
Complete Flask Backend with Single + Bulk + Dashboard + OTP + CSV Download
"""
import os, random, io
import pandas as pd
from flask import Flask, render_template, request, session, redirect, url_for, send_file
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "fraud_model.pkl")
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = "upishield-final-2026"

try:
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    MODEL_LOADED = True
except:
    MODEL_LOADED = False

def get_risk_score(amount, hour, txn_1hr, txn_24hr, is_new, device, sender, receiver):
    score = 0.0
    if 0 <= hour <= 5: score += 0.35
    elif hour >= 22: score += 0.15
    if amount >= 50000: score += 0.30
    elif amount >= 20000: score += 0.18
    elif amount >= 10000: score += 0.08
    if is_new: score += 0.20
    if device: score += 0.15
    if txn_1hr >= 5: score += 0.22
    elif txn_1hr >= 3: score += 0.12
    if txn_24hr >= 15: score += 0.15
    elif txn_24hr >= 8: score += 0.08
    if str(sender).strip() != str(receiver).strip(): score += 0.10
    flags = sum([1 if (0<=hour<=5) else 0, 1 if amount>=50000 else 0,
                 1 if is_new else 0, 1 if device else 0,
                 1 if txn_1hr>=5 else 0, 1 if txn_24hr>=15 else 0])
    if flags >= 4: score += 0.20
    elif flags >= 3: score += 0.10
    return min(score, 1.0)

def classify_risk(score):
    if score < 0.30: return "SAFE", 0
    elif score < 0.70: return "SUSPICIOUS", 0
    return "FRAUD", 1

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    form = request.form
    amount = float(form.get("amount", 0))
    h, m = map(int, form.get("time_val", "12:00").split(":"))
    txn_1hr = int(form.get("txn_count_last_1hr", 0))
    txn_24hr = int(form.get("txn_count_last_24hr", 0))
    is_new = int(form.get("is_new_beneficiary", 0))
    device = int(form.get("device_change_flag", 0))
    sender = form.get("sender_city", "")
    receiver = form.get("receiver_city", "")
    risk_score = get_risk_score(amount, h, txn_1hr, txn_24hr, is_new, device, sender, receiver)
    decision, label = classify_risk(risk_score)
    txn = {"amount": amount, "hour_of_day": f"{h:02d}:{m:02d}",
           "sender_city": sender, "receiver_city": receiver,
           "merchant_category": form.get("txn_type", "Peer Transfer"),
           "payment_gateway": form.get("payment_gateway", "UPI"),
           "state": form.get("state", "Karnataka"),
           "txn_count_last_1hr": txn_1hr, "txn_count_last_24hr": txn_24hr,
           "is_new_beneficiary": is_new, "device_change_flag": device, "fraud_label": label}
    if decision == "FRAUD":
        otp = f"{random.randint(0, 999999):06d}"
        session["pending_otp"] = otp
        session["pending_txn"] = txn
        session["pending_risk_score"] = risk_score
        return render_template("otp.html", risk_score=round(risk_score*100, 2), demo_otp=otp)
    return render_template("result.html", decision=decision,
                           risk_score=round(risk_score*100, 2), txn=txn, otp_verified=None)

@app.route("/verify-otp", methods=["POST"])
def verify_otp():
    entered = request.form.get("otp", "")
    actual = session.pop("pending_otp", None)
    txn = session.pop("pending_txn", None)
    risk_score = session.pop("pending_risk_score", 0.0)
    if txn is None: return redirect(url_for("index"))
    return render_template("result.html", decision="FRAUD",
                           risk_score=round(risk_score*100, 2),
                           txn=txn, otp_verified=(entered == actual))

@app.route("/bulk")
def bulk():
    return render_template("bulk.html")

@app.route("/bulk-predict", methods=["POST"])
def bulk_predict():
    if "csv_file" not in request.files: return redirect(url_for("bulk"))
    file = request.files["csv_file"]
    if file.filename == "": return redirect(url_for("bulk"))
    try:
        df = pd.read_csv(file)
        results = []
        for _, row in df.iterrows():
            try:
                amount = float(row.get("amount", 0))
                hour = int(row.get("hour_of_day", 12))
                txn_1hr = int(row.get("txn_count_last_1hr", 0))
                txn_24hr = int(row.get("txn_count_last_24hr", 0))
                is_new = int(row.get("is_new_beneficiary", 0))
                device = int(row.get("device_change_flag", 0))
                sender = str(row.get("sender_city", ""))
                receiver = str(row.get("receiver_city", ""))
                score = get_risk_score(amount, hour, txn_1hr, txn_24hr, is_new, device, sender, receiver)
                decision, label = classify_risk(score)
                results.append({"amount": amount, "hour_of_day": hour,
                    "sender_city": sender, "receiver_city": receiver,
                    "txn_count_last_1hr": txn_1hr, "txn_count_last_24hr": txn_24hr,
                    "is_new_beneficiary": is_new, "device_change_flag": device,
                    "risk_score_%": round(score*100, 2), "prediction": label, "decision": decision})
            except: continue
        rdf = pd.DataFrame(results)
        rdf.to_csv(os.path.join(RESULTS_FOLDER, "bulk_results.csv"), index=False)
        return render_template("bulk_result.html", results=results[:100],
                               total=len(results),
                               fraud_count=int((rdf["prediction"]==1).sum()),
                               safe_count=int((rdf["decision"]=="SAFE").sum()),
                               suspicious_count=int((rdf["decision"]=="SUSPICIOUS").sum()))
    except Exception as e:
        return f"Error: {str(e)}", 400

@app.route("/download-results")
def download_results():
    path = os.path.join(RESULTS_FOLDER, "bulk_results.csv")
    if not os.path.exists(path): return redirect(url_for("bulk"))
    return send_file(path, as_attachment=True, download_name="fraud_detection_results.csv")

@app.route("/download-template")
def download_template():
    tpl = ("amount,hour_of_day,sender_city,receiver_city,txn_count_last_1hr,txn_count_last_24hr,is_new_beneficiary,device_change_flag\n"
           "500,14,Bengaluru,Bengaluru,0,2,0,0\n95000,3,Bengaluru,Delhi,8,20,1,1\n"
           "12000,22,Mumbai,Chennai,3,9,1,0\n850,11,Hyderabad,Hyderabad,0,3,0,0\n"
           "75000,2,Delhi,Mumbai,6,18,1,1\n")
    buf = io.BytesIO(tpl.encode()); buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="transaction_template.csv", mimetype="text/csv")

if __name__ == "__main__":
    app.run(debug=True)
