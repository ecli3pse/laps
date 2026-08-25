import React, { useState, useMemo, useEffect, useRef } from "react";

/* ---------------------------------------------------------------
   Real trained model, exported from the CreditWise notebook.
   Logistic Regression: precision 0.78 / recall 0.77 / acc 0.865
   --------------------------------------------------------------- */
const MODEL = {
  feature_names: [
    "Applicant_Income","Coapplicant_Income","Age","Dependents","Credit_Score",
    "Existing_Loans","DTI_Ratio","Savings","Collateral_Value","Loan_Amount",
    "Loan_Term","Education_Level","Employment_Status_Salaried",
    "Employment_Status_Self-employed","Employment_Status_Unemployed",
    "Marital_Status_Single","Loan_Purpose_Car","Loan_Purpose_Education",
    "Loan_Purpose_Home","Loan_Purpose_Personal","Property_Area_Semiurban",
    "Property_Area_Urban","Gender_Male","Employer_Category_Government",
    "Employer_Category_MNC","Employer_Category_Private","Employer_Category_Unemployed",
  ],
  coef: [
    0.4580090101812744,-0.009227911207574359,-0.03189765397122207,-0.10713250477574235,
    1.8051925967740647,0.013155824271677725,-1.7595351963477073,0.05314529773097158,
    -0.003130913766032095,-0.21228218492834255,-0.15627587031422416,-0.16754144218741254,
    -0.2612873451525187,-0.13383614207660868,-0.24870061598027632,0.05107883582836606,
    -0.22843062847374235,-0.20452041411574692,-0.1718498861484619,-0.0498218065845752,
    -0.026483632453810167,0.10725298441344551,-0.2846386256253489,-0.04098119026934367,
    0.18764121298551398,0.06979273431177647,0.10690533542028592,
  ],
  intercept: -1.7680925939471626,
  scaler_mean: [
    10910.02554342105,5094.864719736842,39.989722368421056,1.4543302631578945,
    674.4229342105263,1.9446552631578948,0.3484040789473684,9953.86432894737,
    25002.175668421052,20440.30707631579,47.7,0.27375,0.5175,0.18875,0.08875,
    0.33875,0.18875,0.1875,0.1925,0.1775,0.1875,0.52625,0.62625,0.2025,0.14625,0.425,0.08625,
  ],
  scaler_scale: [
    4958.806305634875,2868.2235079598686,10.929601446859195,1.0665994957236982,
    69.16790563713039,1.3590723673579959,0.1394406439613226,5699.333437244647,
    14123.2016080825,11174.127878417426,23.711389668258587,0.4458822013716179,
    0.4996936561534477,0.39130989956810447,0.2843825548447021,0.473284731953187,
    0.3913098995681045,0.3903123748998999,0.3942635539838802,0.382091284904537,
    0.3903123748998999,0.49931046203739815,0.48379844718642906,0.40186284973856445,
    0.3533566717921143,0.49434299833212975,0.2807328578916263,
  ],
  metrics: { precision: 0.783, recall: 0.770, f1: 0.777, accuracy: 0.865 },
};

/* Real stats pulled from loan_approval_data.csv (1000 rows) */
const DATASET_STATS = {
  total: 1000,
  approvalRate: 31.4,
  declineRate: 68.6,
  avgCreditApproved: 727,
  avgCreditDeclined: 652,
  avgDtiApproved: 0.25,
  avgDtiDeclined: 0.39,
  creditBins: [
    { range: "550–592", no: 136, yes: 0 },
    { range: "592–633", no: 163, yes: 0 },
    { range: "633–675", no: 100, yes: 39 },
    { range: "675–716", no: 78, yes: 78 },
    { range: "716–758", no: 74, yes: 90 },
    { range: "758–799", no: 66, yes: 75 },
  ],
};

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

function buildFeatureVector(f) {
  const employment = { Salaried: 0, "Self-employed": 0, Unemployed: 0 };
  if (f.employment !== "Contract" && employment[f.employment] !== undefined) employment[f.employment] = 1;
  const purpose = { Car: 0, Education: 0, Home: 0, Personal: 0 };
  if (f.purpose !== "Business" && purpose[f.purpose] !== undefined) purpose[f.purpose] = 1;
  const property = { Semiurban: 0, Urban: 0 };
  if (f.property !== "Rural" && property[f.property] !== undefined) property[f.property] = 1;
  const employer = { Government: 0, MNC: 0, Private: 0, Unemployed: 0 };
  if (f.employer !== "Business" && employer[f.employer] !== undefined) employer[f.employer] = 1;

  return {
    Applicant_Income: Number(f.income),
    Coapplicant_Income: Number(f.coIncome),
    Age: Number(f.age),
    Dependents: Number(f.dependents),
    Credit_Score: Number(f.creditScore),
    Existing_Loans: Number(f.existingLoans),
    DTI_Ratio: Number(f.dti),
    Savings: Number(f.savings),
    Collateral_Value: Number(f.collateral),
    Loan_Amount: Number(f.loanAmount),
    Loan_Term: Number(f.loanTerm),
    Education_Level: f.education === "Not Graduate" ? 1 : 0,
    Employment_Status_Salaried: employment.Salaried,
    "Employment_Status_Self-employed": employment["Self-employed"],
    Employment_Status_Unemployed: employment.Unemployed,
    Marital_Status_Single: f.marital === "Single" ? 1 : 0,
    Loan_Purpose_Car: purpose.Car,
    Loan_Purpose_Education: purpose.Education,
    Loan_Purpose_Home: purpose.Home,
    Loan_Purpose_Personal: purpose.Personal,
    Property_Area_Semiurban: property.Semiurban,
    Property_Area_Urban: property.Urban,
    Gender_Male: f.gender === "Male" ? 1 : 0,
    Employer_Category_Government: employer.Government,
    Employer_Category_MNC: employer.MNC,
    Employer_Category_Private: employer.Private,
    Employer_Category_Unemployed: employer.Unemployed,
  };
}

function predict(f) {
  const vec = buildFeatureVector(f);
  let z = MODEL.intercept;
  const contributions = [];
  MODEL.feature_names.forEach((name, i) => {
    const raw = vec[name];
    const scaled = (raw - MODEL.scaler_mean[i]) / MODEL.scaler_scale[i];
    const contribution = scaled * MODEL.coef[i];
    z += contribution;
    contributions.push({ name, contribution });
  });
  const prob = sigmoid(z);
  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return { prob, approved: prob >= 0.5, top: contributions.slice(0, 4) };
}

/* ---------------------------------------------------------------
   SWAP-IN POINT FOR YOUR BACKEND
   Right now this runs the model entirely client-side (no network
   call). Once your backend endpoint is ready, replace the body of
   this function with a fetch() to your API and return the same
   shape: { prob, approved, top }.

   Example:
   async function getPrediction(f) {
     const res = await fetch("https://your-api.com/predict", {
       method: "POST",
       headers: { "Content-Type": "application/json" },
       body: JSON.stringify(f),
     });
     const data = await res.json();
     return { prob: data.probability, approved: data.approved, top: data.top_factors };
   }
   --------------------------------------------------------------- */
async function getPrediction(f) {
  return predict(f); // local, synchronous model — replace with fetch() above when backend is live
}

const READABLE = {
  Applicant_Income: "Applicant income",
  Coapplicant_Income: "Co-applicant income",
  Age: "Age",
  Dependents: "Dependents",
  Credit_Score: "Credit score",
  Existing_Loans: "Existing loans",
  DTI_Ratio: "Debt-to-income ratio",
  Savings: "Savings",
  Collateral_Value: "Collateral value",
  Loan_Amount: "Loan amount",
  Loan_Term: "Loan term",
  Education_Level: "Education",
  Employment_Status_Salaried: "Salaried employment",
  "Employment_Status_Self-employed": "Self-employed status",
  Employment_Status_Unemployed: "Unemployment",
  Marital_Status_Single: "Single marital status",
  Loan_Purpose_Car: "Car loan purpose",
  Loan_Purpose_Education: "Education loan purpose",
  Loan_Purpose_Home: "Home loan purpose",
  Loan_Purpose_Personal: "Personal loan purpose",
  Property_Area_Semiurban: "Semiurban property",
  Property_Area_Urban: "Urban property",
  Gender_Male: "Gender (male)",
  Employer_Category_Government: "Government employer",
  Employer_Category_MNC: "MNC employer",
  Employer_Category_Private: "Private employer",
  Employer_Category_Unemployed: "Unemployed employer status",
};

const DEFAULTS = {
  income: 12000, coIncome: 4000, age: 32, dependents: 1, creditScore: 700,
  existingLoans: 1, dti: 0.35, savings: 10000, collateral: 25000, loanAmount: 20000,
  loanTerm: 48, education: "Graduate", employment: "Salaried", marital: "Married",
  purpose: "Home", property: "Urban", gender: "Male", employer: "Private",
};

/* ---------------- Scroll-reveal primitive ---------------- */
function Reveal({ children, className = "", as: Tag = "div", delay = 0 }) {
  const ref = useRef(null);
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([entry]) => { if (entry.isIntersecting) { setShown(true); io.disconnect(); } },
      { threshold: 0.2 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return (
    <Tag
      ref={ref}
      className={`reveal ${shown ? "reveal-in" : ""} ${className}`}
      style={{ transitionDelay: `${delay}ms` }}
    >
      {children}
    </Tag>
  );
}

/* ---------------- Animated counter ---------------- */
function Counter({ to, decimals = 0, suffix = "", duration = 1200 }) {
  const ref = useRef(null);
  const [val, setVal] = useState(0);
  const started = useRef(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting && !started.current) {
          started.current = true;
          const start = performance.now();
          const step = (now) => {
            const t = Math.min(1, (now - start) / duration);
            const eased = 1 - Math.pow(1 - t, 3);
            setVal(to * eased);
            if (t < 1) requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
          io.disconnect();
        }
      },
      { threshold: 0.4 }
    );
    io.observe(el);
    return () => io.disconnect();
  }, [to, duration]);
  return (
    <span ref={ref}>
      {val.toFixed(decimals)}{suffix}
    </span>
  );
}

function Field({ label, unit, children }) {
  return (
    <label className="field">
      <span className="field-label">{label}{unit && <em>{unit}</em>}</span>
      {children}
    </label>
  );
}

export default function App() {
  const [showWelcome, setShowWelcome] = useState(true);
  const [hasAcceptedTerms, setHasAcceptedTerms] = useState(() => {
    try {
      return localStorage.getItem("creditwise-terms-accepted") === "true";
    } catch {
      return false;
    }
  });
  const [form, setForm] = useState(DEFAULTS);
  const [submitted, setSubmitted] = useState(null);
  const [stamping, setStamping] = useState(false);

  useEffect(() => {
    const timer = window.setTimeout(() => setShowWelcome(false), 2400);
    return () => window.clearTimeout(timer);
  }, []);

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setStamping(true);
    setSubmitted(null);
    const result = await getPrediction(form);
    window.setTimeout(() => {
      setSubmitted(result);
      setStamping(false);
    }, 550);
  };

  const gaugeAngle = useMemo(() => {
    const p = submitted ? submitted.prob : 0.5;
    return -90 + p * 180;
  }, [submitted]);

  const maxBin = Math.max(...DATASET_STATS.creditBins.map((b) => b.no + b.yes));

  const scrollToDemo = () => {
    document.getElementById("demo")?.scrollIntoView({ behavior: "smooth" });
  };

  const acceptTerms = () => {
    try {
      localStorage.setItem("creditwise-terms-accepted", "true");
    } catch {
      // The app can still be used if browser storage is unavailable.
    }
    setHasAcceptedTerms(true);
  };

  return (
    <div className="cw-root">
      <style>{CSS}</style>

      {showWelcome && (
        <div className="welcome-overlay" role="status" aria-live="polite">
          <div className="welcome-card">
            <span className="welcome-mark" aria-hidden="true">LAPS</span>
            <p>Welcome to</p>
            <h1>LAPS</h1>
            <span className="welcome-line" aria-hidden="true" />
          </div>
        </div>
      )}

      {!showWelcome && !hasAcceptedTerms && (
        <div className="terms-overlay" role="presentation">
          <section
            className="terms-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="terms-title"
            aria-describedby="terms-description"
          >
            <span className="terms-mark" aria-hidden="true">CW</span>
            <p className="terms-eyebrow">Before you continue</p>
            <h1 id="terms-title">Terms &amp; Conditions</h1>
            <div id="terms-description" className="terms-copy">
              <p>CreditWise is an educational loan-approval demonstration. Its results are estimates, not financial advice or a guaranteed lending decision.</p>
              <p>Do not enter sensitive personal, banking, or identifying information. By continuing, you agree to use this tool responsibly and understand that it does not submit an application to a lender.</p>
            </div>
            <button className="terms-accept" type="button" onClick={acceptTerms} autoFocus>
              I agree &amp; continue
            </button>
          </section>
        </div>
      )}

      {/* ---------- NAV ---------- */}
      <nav className="nav">
        <div className="nav-inner">
          <span className="nav-mark">LAPS</span>
          <div className="nav-tags">
            {["Fintech","Data Visualization","Machine Learning","React","Single Page"].map((t) => (
              <span key={t} className="nav-tag">{t}</span>
            ))}
          </div>
        </div>
      </nav>

      {/* ---------- HERO ---------- */}
      <section className="hero">
        <div className="hero-bg" aria-hidden="true">
          <svg viewBox="0 0 1200 800" preserveAspectRatio="none" className="hero-lines">
            {DATASET_STATS.creditBins.map((b, i) => (
              <line
                key={i}
                x1={i * 200 + 60} y1="800"
                x2={i * 200 + 60} y2={800 - (b.no + b.yes) / maxBin * 620}
                className="hero-line"
                style={{ animationDelay: `${i * 90}ms` }}
              />
            ))}
          </svg>
        </div>
        <div className="hero-content">
          <Reveal className="hero-eyebrow" as="p">1,000 applicants &middot; one underwriting model</Reveal>
          <Reveal delay={80}>
            <h1 className="hero-title">
              Every loan<br /><em>tells a story</em><br />your data<br />already knows.
            </h1>
          </Reveal>
          <Reveal delay={200} as="p" className="hero-sub">
            CreditWise reads the patterns behind approval and rejection —
            income, credit history, debt load — and turns them into a
            live, explainable decision. Built from a real 1,000-row loan
            dataset and a trained logistic regression model.
          </Reveal>
          <Reveal delay={320}>
            <button className="hero-cta" onClick={scrollToDemo}>
              Run the model <span>↓</span>
            </button>
          </Reveal>
        </div>
        <div className="hero-scroll-cue" aria-hidden="true"><span /></div>
      </section>

      {/* ---------- STAT STRIP ---------- */}
      <section className="stats">
        <Reveal className="stat"><div className="stat-num"><Counter to={1000} />+</div><div className="stat-label">applications analyzed</div></Reveal>
        <Reveal className="stat" delay={80}><div className="stat-num"><Counter to={86.5} decimals={1} suffix="%" /></div><div className="stat-label">model accuracy</div></Reveal>
        <Reveal className="stat" delay={160}><div className="stat-num"><Counter to={27} />+</div><div className="stat-label">engineered features</div></Reveal>
        <Reveal className="stat" delay={240}><div className="stat-num"><Counter to={3} /></div><div className="stat-label">algorithms compared</div></Reveal>
      </section>

      {/* ---------- DATA STORY ---------- */}
      <section className="story">
        <Reveal as="p" className="story-eyebrow">The data, before the model</Reveal>
        <Reveal as="h2" className="story-title">
          Approval isn't random. It follows <em>credit score</em>.
        </Reveal>
        <div className="story-grid">
          <Reveal className="chart-card" delay={80}>
            <div className="chart-card-heading">Applicants by credit score band</div>
            <div className="bars">
              {DATASET_STATS.creditBins.map((b) => {
                const total = b.no + b.yes;
                const yesPct = total ? (b.yes / total) * 100 : 0;
                return (
                  <div className="bar-row" key={b.range}>
                    <span className="bar-label">{b.range}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${(total / maxBin) * 100}%` }}>
                        <div className="bar-fill-approved" style={{ width: `${yesPct}%` }} />
                      </div>
                    </div>
                    <span className="bar-count">{total}</span>
                  </div>
                );
              })}
            </div>
            <div className="chart-legend">
              <span><i className="dot dot-gold" /> Approved share</span>
              <span><i className="dot dot-slate" /> Declined share</span>
            </div>
          </Reveal>

          <Reveal className="story-facts" delay={180}>
            <div className="fact">
              <div className="fact-num">727<span>vs</span>652</div>
              <div className="fact-label">Average credit score — approved vs. declined applicants</div>
            </div>
            <div className="fact">
              <div className="fact-num">0.25<span>vs</span>0.39</div>
              <div className="fact-label">Average debt-to-income ratio — approved vs. declined</div>
            </div>
            <div className="fact">
              <div className="fact-num">31.4<span>%</span></div>
              <div className="fact-label">Of all 1,000 applicants were ultimately approved</div>
            </div>
          </Reveal>
        </div>
      </section>

      {/* ---------- LIVE DEMO ---------- */}
      <section id="demo" className="demo-section">
        <Reveal as="p" className="story-eyebrow">Try it yourself</Reveal>
        <Reveal as="h2" className="story-title" delay={60}>
          Run a real application through the model.
        </Reveal>

        <div className="layout">
          <div className="panel paper">
            <div className="panel-heading">
              <span className="roman">I.</span>
              <h3>Applicant ledger</h3>
            </div>
            <p className="lede">Enter the applicant's particulars. Every field feeds the live decision on the right.</p>

            <form onSubmit={handleSubmit} className="ledger-form">
              <div className="section-label">I &middot; Applicant</div>
              <div className="grid grid-2">
                <Field label="Age" unit="years">
                  <input type="number" value={form.age} onChange={set("age")} min="18" max="80" required />
                </Field>
                <Field label="Gender">
                  <select value={form.gender} onChange={set("gender")}>
                    <option>Male</option><option>Female</option>
                  </select>
                </Field>
                <Field label="Marital status">
                  <select value={form.marital} onChange={set("marital")}>
                    <option>Married</option><option>Single</option>
                  </select>
                </Field>
                <Field label="Dependents">
                  <input type="number" value={form.dependents} onChange={set("dependents")} min="0" max="10" required />
                </Field>
                <Field label="Education">
                  <select value={form.education} onChange={set("education")}>
                    <option>Graduate</option><option>Not Graduate</option>
                  </select>
                </Field>
                <Field label="Employment status">
                  <select value={form.employment} onChange={set("employment")}>
                    <option>Salaried</option><option>Self-employed</option>
                    <option>Contract</option><option>Unemployed</option>
                  </select>
                </Field>
                <Field label="Employer category">
                  <select value={form.employer} onChange={set("employer")}>
                    <option>Private</option><option>Government</option>
                    <option>MNC</option><option>Business</option><option>Unemployed</option>
                  </select>
                </Field>
              </div>

              <div className="section-label">II &middot; Financials</div>
              <div className="grid grid-2">
                <Field label="Applicant income" unit="/mo">
                  <input type="number" value={form.income} onChange={set("income")} min="0" required />
                </Field>
                <Field label="Co-applicant income" unit="/mo">
                  <input type="number" value={form.coIncome} onChange={set("coIncome")} min="0" required />
                </Field>
                <Field label="Credit score" unit="300–900">
                  <input type="number" value={form.creditScore} onChange={set("creditScore")} min="300" max="900" required />
                </Field>
                <Field label="Debt-to-income ratio" unit="0–1">
                  <input type="number" step="0.01" value={form.dti} onChange={set("dti")} min="0" max="1" required />
                </Field>
                <Field label="Existing loans">
                  <input type="number" value={form.existingLoans} onChange={set("existingLoans")} min="0" max="10" required />
                </Field>
                <Field label="Savings">
                  <input type="number" value={form.savings} onChange={set("savings")} min="0" required />
                </Field>
              </div>

              <div className="section-label">III &middot; Loan request</div>
              <div className="grid grid-2">
                <Field label="Loan amount">
                  <input type="number" value={form.loanAmount} onChange={set("loanAmount")} min="0" required />
                </Field>
                <Field label="Loan term" unit="months">
                  <input type="number" value={form.loanTerm} onChange={set("loanTerm")} min="6" max="360" required />
                </Field>
                <Field label="Collateral value">
                  <input type="number" value={form.collateral} onChange={set("collateral")} min="0" required />
                </Field>
                <Field label="Loan purpose">
                  <select value={form.purpose} onChange={set("purpose")}>
                    <option>Home</option><option>Car</option><option>Education</option>
                    <option>Personal</option><option>Business</option>
                  </select>
                </Field>
                <Field label="Property area">
                  <select value={form.property} onChange={set("property")}>
                    <option>Urban</option><option>Semiurban</option><option>Rural</option>
                  </select>
                </Field>
              </div>

              <button type="submit" className="submit-btn">Run underwriting model</button>
            </form>
          </div>

          <div className="panel ink">
            <div className="panel-heading light">
              <span className="roman">II.</span>
              <h3>Decision</h3>
            </div>

            <div className="gauge-wrap">
              <svg viewBox="0 0 220 130" className="gauge">
                <path d="M 20 110 A 90 90 0 0 1 200 110" className="gauge-track" />
                <path
                  d="M 20 110 A 90 90 0 0 1 200 110"
                  className="gauge-fill"
                  style={{
                    strokeDasharray: 283,
                    strokeDashoffset: 283 - 283 * (submitted ? submitted.prob : 0),
                  }}
                />
                <line
                  x1="110" y1="110"
                  x2={110 + 78 * Math.cos((gaugeAngle * Math.PI) / 180)}
                  y2={110 + 78 * Math.sin((gaugeAngle * Math.PI) / 180)}
                  className="gauge-needle"
                />
                <circle cx="110" cy="110" r="6" className="gauge-hub" />
              </svg>
              <div className="gauge-readout">
                <span className="gauge-value">{submitted ? `${(submitted.prob * 100).toFixed(0)}%` : "—"}</span>
                <span className="gauge-caption">probability of approval</span>
              </div>
            </div>

            <div className={"stamp-zone" + (stamping ? " stamping" : "") + (submitted ? " settled" : "")}>
              {submitted ? (
                <div className={"stamp " + (submitted.approved ? "stamp-yes" : "stamp-no")}>
                  {submitted.approved ? "Loan Approved" : "Not Approved"}
                </div>
              ) : (
                <div className="stamp-placeholder">Awaiting submission</div>
              )}
            </div>

            {submitted && (
              <div className="factors">
                <div className="factors-heading">What drove this decision</div>
                <ul>
                  {submitted.top.map((c) => (
                    <li key={c.name}>
                      <span className={"factor-dir " + (c.contribution >= 0 ? "up" : "down")}>
                        {c.contribution >= 0 ? "▲" : "▼"}
                      </span>
                      <span className="factor-name">{READABLE[c.name]}</span>
                      <span className="factor-strength">{Math.abs(c.contribution).toFixed(2)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="model-card">
              <div className="model-card-heading">Model performance <em>(held-out test set)</em></div>
              <div className="model-metrics">
                <div><span>{(MODEL.metrics.precision * 100).toFixed(1)}%</span>Precision</div>
                <div><span>{(MODEL.metrics.recall * 100).toFixed(1)}%</span>Recall</div>
                <div><span>{(MODEL.metrics.f1 * 100).toFixed(1)}%</span>F1</div>
                <div><span>{(MODEL.metrics.accuracy * 100).toFixed(1)}%</span>Accuracy</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------- FOOTER ---------- */}
      <footer className="footer">
        <div className="footer-mark">CreditWise</div>
        <div className="footer-tags">
          {["Machine Learning","Logistic Regression","Data Visualization","React","Scroll Storytelling","Explainable AI"].map((t) => (
            <span key={t} className="footer-tag">{t}</span>
          ))}
        </div>
        <p className="footer-note">Built on a real 1,000-row loan dataset. Prediction runs entirely client-side.</p>
      </footer>
    </div>
  );
}

const CSS = `
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,500&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root{
  --ink:#0A0B18;
  --ink-2:#141733;
  --paper:#F3F0FF;
  --paper-2:#E6E1FA;
  --line:#D3CBF5;
  --gold:#7C5CFF;
  --gold-2:#5A3FD6;
  --brick:#FF4667;
  --slate:#6C6A99;
  --text-ink:#ECE9FF;
  --text-ink-dim:#8D8FC2;
  --cyan:#22E3B8;
  --coral:#FF4667;
}
*{box-sizing:border-box;}
html{scroll-behavior:smooth;}
.cw-root{font-family:'Inter',sans-serif;background:var(--ink);color:var(--text-ink);}

/* Opening welcome */
.welcome-overlay{position:fixed;inset:0;z-index:1100;display:grid;place-items:center;overflow:hidden;background:var(--ink);animation:welcomeFade .45s ease 1.95s forwards;}
.welcome-card{text-align:center;animation:welcomeSlide 1.05s cubic-bezier(.16,1,.3,1) both;}
.welcome-mark{font-family:'Fraunces',serif;font-weight:600;color:var(--ink);background:var(--gold);min-width:60px;height:38px;padding:0 10px;border-radius:4px;display:inline-flex;align-items:center;justify-content:center;font-size:13px;letter-spacing:.8px;margin-bottom:22px;}
.welcome-card p{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:2px;text-transform:uppercase;color:var(--text-ink-dim);margin:0 0 8px;}
.welcome-card h1{font-family:'Fraunces',serif;font-weight:600;font-size:clamp(54px,11vw,112px);line-height:.9;letter-spacing:-3px;color:var(--text-ink);margin:0;}
.welcome-line{display:block;width:58px;height:3px;background:var(--gold);margin:28px auto 0;animation:lineGrow .65s ease .65s both;}
@keyframes welcomeSlide{from{opacity:0;transform:translateX(110vw) rotate(4deg);}to{opacity:1;transform:translateX(0) rotate(0);}}
@keyframes welcomeFade{to{opacity:0;visibility:hidden;}}
@keyframes lineGrow{from{transform:scaleX(0);}to{transform:scaleX(1);}}

/* Terms gate */
.terms-overlay{position:fixed;inset:0;z-index:1000;display:grid;place-items:center;padding:24px;background:rgba(5,6,16,.82);backdrop-filter:blur(9px);}
.terms-modal{width:min(100%,600px);max-height:calc(100vh - 48px);overflow:auto;background:var(--paper);color:var(--ink);border:1px solid #D3CBF5;border-radius:8px;padding:38px;box-shadow:0 24px 80px rgba(0,0,0,.45);}
.terms-mark{font-family:'Fraunces',serif;font-weight:600;color:var(--ink);background:var(--gold);width:36px;height:36px;border-radius:4px;display:inline-flex;align-items:center;justify-content:center;font-size:13px;margin-bottom:26px;}
.terms-eyebrow{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:1.3px;text-transform:uppercase;color:var(--gold-2);margin:0 0 10px;}
.terms-modal h1{font-family:'Fraunces',serif;font-size:clamp(30px,5vw,42px);line-height:1.1;margin:0 0 20px;}
.terms-copy{color:#55506F;font-size:14px;line-height:1.65;}
.terms-copy p{margin:0 0 14px;}
.terms-accept{width:100%;margin-top:14px;padding:15px 20px;border:0;border-radius:3px;background:var(--ink);color:var(--paper);font:600 14px 'Inter',sans-serif;cursor:pointer;transition:background .15s,transform .15s;}
.terms-accept:hover,.terms-accept:focus-visible{background:var(--gold-2);transform:translateY(-1px);}
.terms-accept:focus-visible{outline:3px solid var(--cyan);outline-offset:3px;}
@media (max-width:520px){.terms-overlay{padding:16px;}.terms-modal{max-height:calc(100vh - 32px);padding:28px 24px;}}

@media (prefers-reduced-motion: reduce){
  html{scroll-behavior:auto;}
  .reveal, .hero-line, .bar-fill, .bar-fill-approved, .welcome-overlay, .welcome-card, .welcome-line{transition:none !important;animation:none !important;}
}

/* reveal */
.reveal{opacity:0;transform:translateY(22px);transition:opacity .7s cubic-bezier(.2,.6,.2,1), transform .7s cubic-bezier(.2,.6,.2,1);}
.reveal-in{opacity:1;transform:translateY(0);}

/* NAV */
.nav{position:sticky;top:0;z-index:20;background:rgba(10,11,24,0.42);backdrop-filter:blur(16px) saturate(140%);-webkit-backdrop-filter:blur(16px) saturate(140%);border-bottom:1px solid rgba(211,203,245,.16);}
.nav-inner{max-width:1180px;margin:0 auto;padding:16px 28px;display:flex;align-items:center;gap:22px;}
.nav-mark{font-family:'Fraunces',serif;font-weight:600;color:var(--ink);background:var(--gold);min-width:48px;height:32px;padding:0 8px;border-radius:3px;display:flex;align-items:center;justify-content:center;font-size:12px;letter-spacing:.6px;flex-shrink:0;}
.nav-tags{display:flex;gap:8px;flex-wrap:wrap;overflow:hidden;}
.nav-tag{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--text-ink-dim);border:1px solid #282C63;padding:5px 11px;border-radius:20px;white-space:nowrap;}

/* HERO */
.hero{position:relative;min-height:100vh;display:flex;align-items:center;overflow:hidden;padding:0 28px;}
.hero-bg{position:absolute;inset:0;opacity:0.5;}
.hero-lines{width:100%;height:100%;}
.hero-line{stroke:#1E2148;stroke-width:70;animation:growLine 1.4s cubic-bezier(.2,.8,.2,1) forwards;transform-origin:bottom;transform:scaleY(0);}
@keyframes growLine{ to{ transform:scaleY(1); } }
.hero-content{max-width:760px;margin:0 auto;position:relative;z-index:1;padding:120px 0 100px;}
.hero-eyebrow{font-family:'JetBrains Mono',monospace;font-size:12.5px;letter-spacing:1.5px;text-transform:uppercase;color:var(--gold);margin:0 0 22px;}
.hero-title{font-family:'Fraunces',serif;font-weight:600;font-size:clamp(38px,7vw,74px);line-height:1.04;margin:0 0 26px;letter-spacing:-0.5px;}
.hero-title em{font-style:italic;color:var(--gold);font-weight:500;}
.hero-sub{font-size:16.5px;line-height:1.65;color:var(--text-ink-dim);max-width:52ch;margin:0 0 38px;}
.hero-cta{font-family:'Inter',sans-serif;font-weight:600;font-size:15px;background:var(--gold);color:var(--ink);border:none;padding:16px 28px;border-radius:2px;cursor:pointer;display:inline-flex;align-items:center;gap:10px;transition:transform .2s, background .2s;}
.hero-cta:hover{background:#9478FF;transform:translateY(-2px);}
.hero-cta span{font-size:13px;}
.hero-scroll-cue{position:absolute;bottom:36px;left:50%;transform:translateX(-50%);width:22px;height:36px;border:1.5px solid #3A3D75;border-radius:12px;}
.hero-scroll-cue span{display:block;width:3px;height:8px;background:var(--gold);border-radius:2px;margin:6px auto 0;animation:cue 1.6s infinite;}
@keyframes cue{ 0%{opacity:0;transform:translateY(0);} 40%{opacity:1;} 100%{opacity:0;transform:translateY(12px);} }

/* STATS */
.stats{max-width:1180px;margin:0 auto;padding:70px 28px;display:grid;grid-template-columns:repeat(4,1fr);gap:24px;border-bottom:1px solid #1E2148;}
@media (max-width:760px){ .stats{grid-template-columns:repeat(2,1fr);} }
.stat-num{font-family:'Fraunces',serif;font-size:clamp(30px,4vw,46px);font-weight:600;color:#FFFFFF;}
.stat-label{font-size:12.5px;color:rgba(255,255,255,0.65);margin-top:6px;letter-spacing:0.2px;}

/* STORY */
.story{max-width:1180px;margin:0 auto;padding:100px 28px;}
.story-eyebrow{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:1.4px;text-transform:uppercase;color:var(--gold);margin:0 0 14px;}
.story-title{font-family:'Fraunces',serif;font-weight:600;font-size:clamp(26px,4vw,40px);line-height:1.2;margin:0 0 50px;max-width:20ch;}
.story-title em{color:var(--gold);font-style:italic;font-weight:500;}
.story-grid{display:grid;grid-template-columns:1.3fr 1fr;gap:40px;align-items:start;}
@media (max-width:860px){ .story-grid{grid-template-columns:1fr;} }

.chart-card{background:var(--ink-2);border:1px solid #242759;border-radius:6px;padding:30px 28px;}
.chart-card-heading{font-size:13px;color:var(--text-ink-dim);margin-bottom:22px;}
.bars{display:flex;flex-direction:column;gap:14px;}
.bar-row{display:grid;grid-template-columns:64px 1fr 34px;align-items:center;gap:12px;}
.bar-label{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--text-ink-dim);}
.bar-track{height:16px;background:#1E2148;border-radius:3px;overflow:hidden;}
.bar-fill{height:100%;background:#2A2D57;border-radius:3px;transition:width 1s cubic-bezier(.2,.8,.2,1);position:relative;}
.bar-fill-approved{height:100%;background:var(--cyan);}
.bar-count{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--text-ink-dim);text-align:right;}
.chart-legend{display:flex;gap:20px;margin-top:20px;font-size:11.5px;color:var(--text-ink-dim);}
.chart-legend span{display:flex;align-items:center;gap:6px;}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot-gold{background:var(--cyan);}
.dot-slate{background:#2A2D57;}

.story-facts{display:flex;flex-direction:column;gap:28px;}
.fact-num{font-family:'Fraunces',serif;font-size:32px;font-weight:600;color:var(--text-ink);display:flex;align-items:baseline;gap:8px;}
.fact-num span{font-family:'Inter',sans-serif;font-size:14px;color:var(--text-ink-dim);font-weight:400;}
.fact-label{font-size:13px;color:var(--text-ink-dim);margin-top:6px;line-height:1.5;max-width:36ch;}

/* DEMO */
.demo-section{max-width:1180px;margin:0 auto;padding:20px 28px 100px;}
.layout{display:grid;grid-template-columns:1.25fr 1fr;gap:0;border:1px solid #242759;border-radius:8px;overflow:hidden;}
@media (max-width:900px){ .layout{grid-template-columns:1fr;} }

.panel{padding:36px 40px 48px;}
.panel.paper{background:var(--paper);color:var(--ink);}
.panel.ink{background:var(--ink-2);color:var(--text-ink);}

.panel-heading{display:flex;align-items:baseline;gap:10px;margin-bottom:6px;}
.panel-heading .roman{font-family:'JetBrains Mono',monospace;color:var(--gold);font-size:14px;}
.panel-heading h3{font-family:'Fraunces',serif;font-weight:600;font-size:24px;margin:0;}
.panel.ink .panel-heading h3{color:var(--text-ink);}

.lede{color:var(--slate);font-size:14px;max-width:46ch;margin:0 0 28px;line-height:1.55;}

.section-label{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:1.2px;text-transform:uppercase;color:var(--gold-2);border-top:1px solid var(--line);padding-top:18px;margin:26px 0 14px;}
.ledger-form .section-label:first-of-type{margin-top:0;border-top:none;padding-top:0;}

.grid{display:grid;gap:16px 20px;}
.grid-2{grid-template-columns:1fr 1fr;}
@media (max-width:520px){ .grid-2{grid-template-columns:1fr;} }

.field{display:flex;flex-direction:column;gap:6px;}
.field-label{font-size:12.5px;color:var(--slate);font-weight:600;display:flex;gap:6px;align-items:baseline;}
.field-label em{font-style:normal;font-weight:400;color:#9a9280;font-size:11px;}
.field input, .field select{font-family:'JetBrains Mono',monospace;font-size:14px;background:transparent;border:none;border-bottom:1.5px solid var(--line);padding:6px 2px;color:var(--ink);outline:none;transition:border-color .15s;}
.field input:focus, .field select:focus{border-color:var(--gold-2);}

.submit-btn{margin-top:32px;width:100%;background:var(--ink);color:var(--paper);font-family:'Inter',sans-serif;font-weight:600;font-size:14.5px;letter-spacing:0.3px;padding:15px;border:none;border-radius:2px;cursor:pointer;transition:background .15s;}
.submit-btn:hover{background:#000;}

.gauge-wrap{position:relative;display:flex;flex-direction:column;align-items:center;margin:8px 0 4px;}
.gauge{width:220px;height:130px;overflow:visible;}
.gauge-track{fill:none;stroke:#282C63;stroke-width:14;}
.gauge-fill{fill:none;stroke:var(--gold);stroke-width:14;stroke-linecap:round;transition:stroke-dashoffset .6s cubic-bezier(.4,0,.2,1);}
.gauge-needle{stroke:var(--text-ink);stroke-width:2.5;stroke-linecap:round;transition:all .6s cubic-bezier(.4,0,.2,1);}
.gauge-hub{fill:var(--text-ink);}
.gauge-readout{display:flex;flex-direction:column;align-items:center;margin-top:-18px;}
.gauge-value{font-family:'Fraunces',serif;font-size:34px;font-weight:600;}
.gauge-caption{font-size:11.5px;color:var(--text-ink-dim);letter-spacing:0.3px;}

.stamp-zone{display:flex;align-items:center;justify-content:center;height:86px;margin:22px 0 6px;border:1px dashed #333c50;border-radius:4px;}
.stamp-placeholder{color:var(--text-ink-dim);font-size:13px;font-family:'JetBrains Mono',monospace;}
.stamp{font-family:'Fraunces',serif;font-weight:600;font-size:24px;letter-spacing:1px;padding:10px 22px;border:3px solid currentColor;border-radius:4px;transform:rotate(-3deg) scale(0.7);opacity:0;white-space:nowrap;}
.stamp-zone.stamping .stamp{opacity:0;}
.stamp-zone.settled .stamp{animation:stampIn .4s cubic-bezier(.2,1.4,.4,1) forwards;}
@keyframes stampIn{ to{ transform:rotate(-3deg) scale(1); opacity:1; } }
.stamp-yes{color:var(--cyan);}
.stamp-no{color:var(--coral);}

.factors{margin-top:8px;padding-top:20px;border-top:1px solid #282C63;}
.factors-heading{font-size:12px;letter-spacing:0.5px;color:var(--text-ink-dim);margin-bottom:12px;text-transform:uppercase;font-family:'JetBrains Mono',monospace;}
.factors ul{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px;}
.factors li{display:flex;align-items:center;gap:10px;font-size:13.5px;}
.factor-dir{font-size:11px;width:14px;}
.factor-dir.up{color:var(--cyan);}
.factor-dir.down{color:var(--coral);}
.factor-name{flex:1;color:var(--text-ink);}
.factor-strength{font-family:'JetBrains Mono',monospace;color:var(--text-ink-dim);font-size:12px;}

.model-card{margin-top:28px;padding-top:20px;border-top:1px solid #282C63;}
.model-card-heading{font-size:12px;color:var(--text-ink-dim);margin-bottom:14px;}
.model-card-heading em{font-style:normal;color:#5d6779;}
.model-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;}
.model-metrics div{display:flex;flex-direction:column;gap:2px;}
.model-metrics span{font-family:'JetBrains Mono',monospace;font-size:17px;color:var(--gold);font-weight:600;}
.model-metrics div{font-size:10.5px;color:var(--text-ink-dim);text-transform:uppercase;letter-spacing:0.4px;}

/* FOOTER */
.footer{max-width:1180px;margin:0 auto;padding:60px 28px 90px;text-align:center;border-top:1px solid #1E2148;}
.footer-mark{font-family:'Fraunces',serif;font-size:20px;font-weight:600;color:var(--gold);margin-bottom:18px;}
.footer-tags{display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin-bottom:20px;}
.footer-tag{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--text-ink-dim);border:1px solid #282C63;padding:6px 13px;border-radius:20px;}
.footer-note{font-size:12.5px;color:#5d6779;}
`;
