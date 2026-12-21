
import { useCallback, useEffect, useState } from "react";

import {
  Activity,
  BrainCircuit,
  Building2,
  ChartNoAxesCombined,
  CheckCircle2,
  Cloud,
  Database,
  FileText,
  LayoutDashboard,
  LockKeyhole,
  Menu,
  Network,
  Settings,
  ShieldCheck,
  Wifi,
  XCircle,
  RefreshCw,
  Download,
  BookOpen,
  Server,
  Clock,
} from "lucide-react";

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  adminLogin,
  checkBackendHealth,
  getGlobalModel,
  getAdminToken,
  logoutAdmin,
} from "./api";
import "./App.css";

// ========================================================
// NAVIGATION
// ========================================================

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Hospital Network", icon: Building2 },
  { label: "Federated Learning", icon: BrainCircuit },
  { label: "Privacy & Security", icon: ShieldCheck },
  { label: "Analytics", icon: ChartNoAxesCombined },
  { label: "Reports", icon: FileText },
  { label: "Documentation", icon: BookOpen },
  { label: "Settings", icon: Settings },
];

const hospitalColors = ["blue", "purple", "green"];

// ========================================================
// MAIN APPLICATION
// ========================================================

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [isAuthenticated, setIsAuthenticated] = useState(
    () => Boolean(getAdminToken())
  );
  const [loginError, setLoginError] = useState("");
  const [loginLoading, setLoginLoading] = useState(false);

  const [backendStatus, setBackendStatus] = useState("checking");
  const [backendData, setBackendData] = useState(null);
  const [lastChecked, setLastChecked] = useState(null);

  const [globalModel, setGlobalModel] = useState(null);
  const [modelError, setModelError] = useState("");
  const [modelLoading, setModelLoading] = useState(false);

  // ------------------------------------------------------
  // FETCH LIVE BACKEND DATA
  // ------------------------------------------------------

  const refreshBackendStatus = useCallback(async () => {
    setBackendStatus("checking");

    try {
      const data = await checkBackendHealth();

      setBackendData(data);
      setBackendStatus("connected");
      setLastChecked(new Date());
    } catch (error) {
      console.error("Backend request failed:", error);

      setBackendStatus("disconnected");
      setBackendData(null);
      setLastChecked(new Date());
    }
  }, []);

  // ------------------------------------------------------
  // ADMINISTRATOR AUTHENTICATION
  // ------------------------------------------------------

  const handleAdminLogin = async (secret) => {
    setLoginLoading(true);
    setLoginError("");

    try {
      await adminLogin(secret);
      setIsAuthenticated(true);
      await refreshBackendStatus();
    } catch (error) {
      logoutAdmin();
      setIsAuthenticated(false);
      setLoginError(
        error.response?.data?.detail ||
          error.message ||
          "Unable to log in. Check your administrator secret and backend."
      );
    } finally {
      setLoginLoading(false);
    }
  };

  const handleAdminLogout = () => {
    logoutAdmin();
    setIsAuthenticated(false);
    setBackendData(null);
    setBackendStatus("checking");
    setLastChecked(null);
    setGlobalModel(null);
    setModelError("");
    setModelLoading(false);
    setActivePage("Overview");
  };

  // ------------------------------------------------------
  // HANDLE EXPIRED OR REJECTED ADMINISTRATOR SESSIONS
  // ------------------------------------------------------

  useEffect(() => {
    const handleSessionExpired = () => {
      logoutAdmin();
      setIsAuthenticated(false);
      setBackendData(null);
      setBackendStatus("checking");
      setLastChecked(null);
      setGlobalModel(null);
      setModelError("");
      setModelLoading(false);
      setActivePage("Overview");
      setLoginError("Your session expired. Please sign in again.");
    };

    window.addEventListener("medifed:session-expired", handleSessionExpired);

    return () => {
      window.removeEventListener(
        "medifed:session-expired",
        handleSessionExpired
      );
    };
  }, []);

  // ------------------------------------------------------
  // AUTOMATIC REFRESH EVERY 5 SECONDS
  // ------------------------------------------------------

  useEffect(() => {
    if (!isAuthenticated) return undefined;

    // Defer the initial request so the effect does not synchronously
    // trigger React state updates during effect execution.
    const initialCheck = setTimeout(() => {
      refreshBackendStatus();
    }, 0);

    const interval = setInterval(() => {
      refreshBackendStatus();
    }, 5000);

    return () => {
      clearTimeout(initialCheck);
      clearInterval(interval);
    };
  }, [isAuthenticated, refreshBackendStatus]);

  // ------------------------------------------------------
  // FETCH GLOBAL MODEL PARAMETERS
  // ------------------------------------------------------

  useEffect(() => {
    if (!isAuthenticated) {
      setGlobalModel(null);
      setModelError("");
      setModelLoading(false);
      return undefined;
    }

    let cancelled = false;

    const loadGlobalModel = async () => {
      try {
        setModelLoading(true);
        const data = await getGlobalModel();

        if (cancelled) return;

        if (
          !data ||
          !Array.isArray(data.weights) ||
          !data.weights.every((value) => Number.isFinite(Number(value))) ||
          !Number.isFinite(Number(data.bias))
        ) {
          throw new Error("The coordinator returned invalid model parameters.");
        }

        setGlobalModel(data);
        setModelError("");
      } catch (error) {
        if (!cancelled) {
          console.error("Global model request failed:", error);
          setModelError(
            error.response?.data?.detail ||
              error.message ||
              "Unable to load global model."
          );
        }
      } finally {
        if (!cancelled) {
          setModelLoading(false);
        }
      }
    };

    loadGlobalModel();
    const interval = window.setInterval(loadGlobalModel, 10000);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [isAuthenticated]);

  // ------------------------------------------------------
  // LIVE BACKEND VALUES
  // ------------------------------------------------------

  const configuredHospitals =
    backendData?.configured_hospitals ?? [];

  const participatingHospitals =
    backendData?.participating_hospitals ?? [];

  const totalHospitals =
    backendData?.configured_hospital_count ??
    configuredHospitals.length;

  const participatingCount =
    backendData?.participating_hospital_count ??
    participatingHospitals.length;

  const currentRound = backendData?.current_round ?? 0;
  const totalRounds = backendData?.total_rounds ?? 0;
  const completedRounds = backendData?.completed_rounds ?? 0;

  const trainingFinished =
    backendData?.training_finished ?? false;

  const trainingProgress =
    totalRounds > 0
      ? Math.min(100, (completedRounds / totalRounds) * 100)
      : 0;

  const trainingHistory = (backendData?.history ?? []).map((item) => ({
    round: `R${item.Round}`,
    participatingHospitals: item.Participating_Hospitals,
    aggregation: item.Aggregation,
  }));

  // ------------------------------------------------------
  // CSV REPORT DOWNLOAD
  // ------------------------------------------------------

  function downloadReport() {
    const rows = [
      ["Round", "Participating Hospitals", "Aggregation"],
      ...trainingHistory.map((item) => [
        item.round,
        item.participatingHospitals,
        item.aggregation,
      ]),
    ];

    const csv = rows
      .map((row) =>
        row.map((value) => `"${String(value ?? "").replaceAll('"', '""')}"`).join(",")
      )
      .join("\n");

    const blob = new Blob([csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "medifed-aggregation-history.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
  }

  // ======================================================
  // PAGE CONTENT
  // ======================================================

  function renderPage() {
    switch (activePage) {

      // ==================================================
      // OVERVIEW
      // ==================================================

      case "Overview":
        return (
          <>
            <WelcomeSection
              eyebrow="HEALTHCARE INTELLIGENCE PLATFORM"
              title="Overview"
              description="Monitor your federated learning network and backend services."
              onRefresh={refreshBackendStatus}
            />

            <section className="metrics-grid">
              <MetricCard
                icon={Building2}
                label="Configured hospitals"
                value={formatNumber(totalHospitals)}
                detail="Registered coordinator nodes"
                color="blue"
              />

              <MetricCard
                icon={BrainCircuit}
                label="Coordinator round"
                value={backendData ? `${currentRound} / ${totalRounds}` : "--"}
                detail="Live coordinator response"
                color="purple"
              />

              <MetricCard
                icon={Wifi}
                label="Backend connection"
                value={backendStatus === "connected" ? "Online" : backendStatus === "checking" ? "Checking" : "Offline"}
                detail="HTTPS health check"
                color="green"
              />

              <MetricCard
                icon={ChartNoAxesCombined}
                label="Completed rounds"
                value={backendData ? String(completedRounds) : "--"}
                detail="Successful aggregations"
                color="orange"
              />
            </section>

            <section className="content-grid">
              <div className="panel">
                <PanelHeader
                  title="Federated aggregation activity"
                  description="Participating hospitals per completed round"
                  chip="Live data"
                />

                <ParticipationChart
                  data={trainingHistory}
                  totalHospitals={totalHospitals}
                />
              </div>

              <HospitalSummary
                hospitals={configuredHospitals}
                participating={participatingHospitals}
              />
            </section>

            <section className="bottom-grid">
              <TrainingProgress
                completed={completedRounds}
                total={totalRounds}
                progress={trainingProgress}
                finished={trainingFinished}
              />

              <SecurityOverview />
            </section>

            <CoordinatorInformation data={backendData} />
          </>
        );

      // ==================================================
      // HOSPITAL NETWORK
      // ==================================================

      case "Hospital Network":
        return (
          <>
            <WelcomeSection
              eyebrow="NETWORK MANAGEMENT"
              title="Hospital Network"
              description="Monitor registered hospital clients and update submissions."
              onRefresh={refreshBackendStatus}
            />

            <section className="metrics-grid">
              <MetricCard
                icon={Building2}
                label="Registered hospitals"
                value={formatNumber(totalHospitals)}
                detail="Configured nodes"
                color="blue"
              />

              <MetricCard
                icon={Wifi}
                label="Submitted updates"
                value={formatNumber(participatingCount)}
                detail="Current round submissions"
                color="green"
              />

              <MetricCard
                icon={Clock}
                label="Current round"
                value={backendData ? String(currentRound) : "--"}
                detail="Coordinator round"
                color="purple"
              />

              <MetricCard
                icon={Activity}
                label="Awaiting updates"
                value={formatNumber(
                  Math.max(0, totalHospitals - participatingCount)
                )}
                detail="Not yet submitted"
                color="orange"
              />
            </section>

            <section className="panel">
              <PanelHeader
                title="Hospital clients"
                description="Registration and current-round submission status"
              />

              <div className="hospital-monitor-grid">
                {configuredHospitals.map((hospital, index) => {
                  const submitted =
                    participatingHospitals.includes(hospital);

                  return (
                    <HospitalCard
                      key={hospital}
                      hospital={hospital}
                      index={index}
                      submitted={submitted}
                    />
                  );
                })}
              </div>

              {configuredHospitals.length === 0 && (
                <EmptyState message="No hospital information available." />
              )}

              <p className="chart-note">
                Registered does not mean online. Submission status only
                indicates whether the coordinator has received an update
                in the current round.
              </p>
            </section>
          </>
        );

      // ==================================================
      // FEDERATED LEARNING
      // ==================================================

      case "Federated Learning":
        return (
          <>
            <WelcomeSection
              eyebrow="DISTRIBUTED MODEL TRAINING"
              title="Federated Learning"
              description="Monitor federated training and secure aggregation progress."
              onRefresh={refreshBackendStatus}
            />

            <section className="metrics-grid">
              <MetricCard
                icon={BrainCircuit}
                label="Current round"
                value={backendData ? `${currentRound}/${totalRounds}` : "--"}
                detail="Coordinator round"
                color="purple"
              />

              <MetricCard
                icon={CheckCircle2}
                label="Completed rounds"
                value={String(completedRounds)}
                detail="Successful aggregations"
                color="green"
              />

              <MetricCard
                icon={Building2}
                label="Participating hospitals"
                value={String(participatingCount)}
                detail="Current round submissions"
                color="blue"
              />

              <MetricCard
                icon={Activity}
                label="Training status"
                value={trainingFinished ? "Complete" : backendData ? "Active" : "Unknown"}
                detail="Coordinator status"
                color="orange"
              />
            </section>

            <TrainingProgress
              completed={completedRounds}
              total={totalRounds}
              progress={trainingProgress}
              finished={trainingFinished}
            />

            <section className="panel">
              <PanelHeader
                title="Aggregation configuration"
                description="Coordinator configuration"
              />

              <ModuleRow
                icon={Network}
                title="Aggregation method"
                detail={backendData?.aggregation_method ?? "Unavailable"}
              />

              <ModuleRow
                icon={Database}
                title="Global model"
                detail="Model is maintained by the coordinator."
              />

              <ModuleRow
                icon={Building2}
                title="Hospital participation"
                detail={`${participatingCount} of ${totalHospitals} hospitals have submitted in the current round.`}
              />
            </section>

            <section className="panel">
              <PanelHeader
                title="Global model parameters"
                description="Live parameters returned by the coordinator"
                chip={modelLoading ? "Refreshing" : globalModel ? "Loaded" : "Unavailable"}
              />

              {modelError && !globalModel && (
                <p className="chart-note" role="alert">
                  {modelError}
                </p>
              )}

              {globalModel ? (
                <>
                  <ModuleRow
                    icon={BrainCircuit}
                    title="Model round"
                    detail={`${globalModel.current_round ?? "Unknown"} / ${totalRounds}`}
                  />

                  <ModuleRow
                    icon={Activity}
                    title="Model bias"
                    detail={Number(globalModel.bias).toFixed(6)}
                  />

                  <ModuleRow
                    icon={Database}
                    title="Number of weights"
                    detail={String(globalModel.weights.length)}
                  />

                  <div className="model-weights">
                    <h3>Model weights</h3>
                    {globalModel.weights.map((weight, index) => (
                      <ModuleRow
                        key={`model-weight-${index}`}
                        icon={Activity}
                        title={`Feature ${index + 1}`}
                        detail={Number(weight).toFixed(6)}
                      />
                    ))}
                  </div>

                  {modelError && (
                    <p className="chart-note" role="status">
                      Last refresh failed; showing the most recently loaded model.
                    </p>
                  )}
                </>
              ) : (
                !modelError && (
                  <p className="chart-note">
                    {modelLoading
                      ? "Loading global model parameters..."
                      : "Global model parameters are not available."}
                  </p>
                )
              )}
            </section>

            <section className="panel">
              <PanelHeader
                title="Completed training rounds"
                description="Actual coordinator aggregation history"
              />

              <RoundHistory history={trainingHistory} />
            </section>
          </>
        );

      // ==================================================
      // PRIVACY AND SECURITY
      // ==================================================

      case "Privacy & Security":
        return (
          <>
            <WelcomeSection
              eyebrow="PLATFORM PROTECTION"
              title="Privacy & Security"
              description="Review authentication, transport security and privacy experiments."
            />

            <section className="metrics-grid">
              <MetricCard
                icon={LockKeyhole}
                label="Authentication"
                value="JWT"
                detail="Hospital API authentication"
                color="blue"
              />

              <MetricCard
                icon={Cloud}
                label="Transport security"
                value="HTTPS"
                detail="Local development TLS"
                color="green"
              />

              <MetricCard
                icon={ShieldCheck}
                label="Secure aggregation"
                value="Prototype"
                detail="Pairwise masking"
                color="purple"
              />

              <MetricCard
                icon={Database}
                label="Differential privacy"
                value="Experimental"
                detail="Separate DP experiment"
                color="orange"
              />
            </section>

            <SecurityOverview />

            <section className="panel">
              <h3>Security considerations</h3>
              <p>
                Federated learning does not automatically guarantee privacy.
                Model updates can potentially reveal information.
              </p>
              <p>
                The current pairwise masking implementation is an educational
                prototype. It assumes all configured hospitals participate
                and does not implement dropout recovery or a formal security
                proof.
              </p>
              <p>
                Differential privacy is a separate experiment and should not
                be considered formally certified without privacy accounting
                and validation.
              </p>
              <p>
                Local development TLS certificates should be replaced with
                appropriately managed certificates before deployment.
              </p>
            </section>
          </>
        );

      // ==================================================
      // ANALYTICS
      // ==================================================

      case "Analytics":
        return (
          <>
            <WelcomeSection
              eyebrow="TRAINING INSIGHTS"
              title="Analytics"
              description="Analyze actual coordinator aggregation history."
              onRefresh={refreshBackendStatus}
            />

            <section className="metrics-grid">
              <MetricCard
                icon={ChartNoAxesCombined}
                label="Completed rounds"
                value={String(completedRounds)}
                detail="Aggregation history"
                color="blue"
              />

              <MetricCard
                icon={Building2}
                label="Configured hospitals"
                value={String(totalHospitals)}
                detail="Coordinator nodes"
                color="purple"
              />

              <MetricCard
                icon={Activity}
                label="Current participants"
                value={String(participatingCount)}
                detail="Current round"
                color="green"
              />

              <MetricCard
                icon={BrainCircuit}
                label="Total rounds"
                value={String(totalRounds)}
                detail="Training configuration"
                color="orange"
              />
            </section>

            <section className="panel">
              <PanelHeader
                title="Hospital participation by round"
                description="Number of hospitals in completed aggregations"
              />

              <ParticipationChart
                data={trainingHistory}
                totalHospitals={totalHospitals}
              />

              <p className="chart-note">
                This chart shows participation, not model accuracy.
              </p>
            </section>

            <section className="panel">
              <PanelHeader
                title="Round history"
                description="Completed coordinator aggregations"
              />
              <RoundHistory history={trainingHistory} />
            </section>
          </>
        );

      // ==================================================
      // REPORTS
      // ==================================================

      case "Reports":
        return (
          <>
            <WelcomeSection
              eyebrow="EXPERIMENT RECORDS"
              title="Reports"
              description="View and export federated aggregation history."
              onRefresh={refreshBackendStatus}
            />

            <section className="metrics-grid">
              <MetricCard
                icon={FileText}
                label="Available records"
                value={String(trainingHistory.length)}
                detail="Completed aggregation rounds"
                color="blue"
              />

              <MetricCard
                icon={Building2}
                label="Configured hospitals"
                value={String(totalHospitals)}
                detail="Coordinator configuration"
                color="purple"
              />
            </section>

            <section className="panel">
              <PanelHeader
                title="Export experiment history"
                description="Download the coordinator's available aggregation records"
              />

              <button
                className="refresh-button"
                onClick={downloadReport}
                disabled={trainingHistory.length === 0}
              >
                <Download size={16} />
                Download CSV report
              </button>

              {trainingHistory.length === 0 && (
                <p className="chart-note">
                  No completed aggregation rounds are available to export.
                </p>
              )}
            </section>

            <section className="panel">
              <PanelHeader
                title="Aggregation records"
                description="Actual coordinator history"
              />
              <RoundHistory history={trainingHistory} />
            </section>
          </>
        );

      // ==================================================
      // DOCUMENTATION
      // ==================================================

      case "Documentation":
        return (
          <>
            <WelcomeSection
              eyebrow="PROJECT KNOWLEDGE BASE"
              title="Documentation"
              description="MediFed AI architecture and API reference."
            />

            <section className="panel">
              <PanelHeader
                title="Platform architecture"
                description="Main project components"
              />

              <ModuleRow
                icon={Building2}
                title="Hospital clients"
                detail="Train models locally using hospital datasets."
              />

              <ModuleRow
                icon={Network}
                title="Coordinator API"
                detail="Receives masked updates and coordinates aggregation."
              />

              <ModuleRow
                icon={BrainCircuit}
                title="Federated aggregation"
                detail="Combines masked client updates into a global model."
              />

              <ModuleRow
                icon={ChartNoAxesCombined}
                title="React dashboard"
                detail="Displays coordinator state and experiment history."
              />
            </section>

            <section className="panel">
              <PanelHeader
                title="API reference"
                description="Available FastAPI endpoints"
              />

              <ApiEndpoint method="GET" path="/" description="Coordinator health check" />
              <ApiEndpoint method="GET" path="/dashboard" description="Dashboard operational information" />
              <ApiEndpoint method="POST" path="/token" description="Hospital authentication" />
              <ApiEndpoint method="GET" path="/model" description="Download global model (authenticated)" />
              <ApiEndpoint method="POST" path="/updates" description="Submit masked model update (authenticated)" />
              <ApiEndpoint method="GET" path="/status" description="Coordinator status (authenticated)" />
              <ApiEndpoint method="GET" path="/history" description="Training history (authenticated)" />
            </section>

            <section className="panel">
              <h3>Interactive API documentation</h3>
              <p>Inspect and test your FastAPI endpoints using Swagger UI.</p>
              <a
                href="https://localhost:8003/docs"
                target="_blank"
                rel="noreferrer"
              >
                Open FastAPI Swagger documentation
              </a>
            </section>
          </>
        );

      // ==================================================
      // SETTINGS
      // ==================================================

      case "Settings":
        return (
          <>
            <WelcomeSection
              eyebrow="CONFIGURATION"
              title="Settings"
              description="View dashboard and coordinator configuration."
              onRefresh={refreshBackendStatus}
            />

            <section className="panel">
              <PanelHeader
                title="Backend configuration"
                description="Current connection settings"
              />

              <SettingRow
                label="API URL"
                value={
                  import.meta.env.VITE_API_BASE_URL ||
                  "https://localhost:8003"
                }
              />

              <SettingRow
                label="Connection status"
                value={backendStatus}
              />

              <SettingRow
                label="Refresh interval"
                value="5 seconds"
              />

              <button
                className="refresh-button"
                onClick={refreshBackendStatus}
              >
                <RefreshCw size={15} />
                Test connection
              </button>
            </section>

            <section className="panel">
              <PanelHeader
                title="Coordinator configuration"
                description="Values supplied by the backend"
              />

              <SettingRow label="Project" value={backendData?.project ?? "Unavailable"} />
              <SettingRow label="Service" value={backendData?.service ?? "Unavailable"} />
              <SettingRow label="Current round" value={String(currentRound)} />
              <SettingRow label="Total rounds" value={String(totalRounds)} />
              <SettingRow label="Configured hospitals" value={String(totalHospitals)} />
              <SettingRow label="Aggregation method" value={backendData?.aggregation_method ?? "Unavailable"} />
            </section>
          </>
        );

      default:
        return <EmptyState message="Page not found." />;
    }
  }

  // ======================================================
  // APPLICATION LAYOUT
  // ======================================================

  if (!isAuthenticated) {
    return (
      <AdminLogin
        onLogin={handleAdminLogin}
        error={loginError}
        loading={loginLoading}
      />
    );
  }

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>

        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={24} />
          </div>

          <div>
            <h2>
              MediFed<span> AI</span>
            </h2>
            <p>FEDERATED INTELLIGENCE</p>
          </div>
        </div>

        <div className="workspace">
          <div className="workspace-icon">
            <Network size={18} />
          </div>

          <div>
            <p>WORKSPACE</p>
            <strong>Healthcare Network</strong>
          </div>
        </div>

        <p className="nav-heading">PLATFORM</p>

        <nav className="navigation">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.label}
                className={`nav-item ${
                  activePage === item.label ? "active" : ""
                }`}
                onClick={() => {
                  setActivePage(item.label);
                  setSidebarOpen(false);
                  window.scrollTo({ top: 0, behavior: "smooth" });
                }}
              >
                <Icon size={19} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="user-profile">
            <div className="avatar">EK</div>
            <div>
              <strong>Project Admin</strong>
              <p>Administrator</p>
            </div>
          </div>
        </div>
      </aside>

      {sidebarOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* MAIN CONTENT */}

      <main className="main-content">

        <header className="topbar">

          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle menu"
            >
              {sidebarOpen ? (
                <XCircle size={20} />
              ) : (
                <Menu size={20} />
              )}
            </button>

            <div>
              <p className="breadcrumb">
                Platform / {activePage}
              </p>
              <h1>{activePage}</h1>
            </div>
          </div>

          <div className="topbar-right">

            <div className={`system-status ${backendStatus}`}>
              {backendStatus === "connected" && (
                <CheckCircle2 size={15} />
              )}

              {backendStatus === "disconnected" && (
                <XCircle size={15} />
              )}

              {backendStatus === "checking" && (
                <RefreshCw size={15} className="spin" />
              )}

              {backendStatus === "connected" && "Backend connected"}
              {backendStatus === "disconnected" && "Backend disconnected"}
              {backendStatus === "checking" && "Checking backend"}
            </div>

            <button
              className="icon-button"
              onClick={refreshBackendStatus}
              title="Refresh backend status"
              aria-label="Refresh backend status"
            >
              <RefreshCw size={17} />
            </button>

            <button
              className="refresh-button"
              onClick={handleAdminLogout}
              title="Log out of administrator dashboard"
            >
              <LockKeyhole size={15} />
              Logout
            </button>
          </div>
        </header>

        {/* CONNECTION PANEL */}

        <div className="connection-panel">

          <div className="connection-icon">
            <Cloud size={25} />
          </div>

          <div className="connection-info">
            <h3>FastAPI Coordinator</h3>
            <p>
              {import.meta.env.VITE_API_BASE_URL ||
                "https://localhost:8003"}
            </p>

            <span className={`connection-label ${backendStatus}`}>
              {backendStatus === "connected" && "Service is responding"}
              {backendStatus === "disconnected" && "Unable to reach service"}
              {backendStatus === "checking" && "Checking service availability"}
            </span>
          </div>

          <div className="connection-details">
            {backendData?.project && (
              <span>{backendData.project}</span>
            )}

            {backendData?.service && (
              <span>{backendData.service}</span>
            )}

            {lastChecked && (
              <span>
                Last checked: {lastChecked.toLocaleTimeString()}
              </span>
            )}
          </div>
        </div>

        {/* PAGE CONTENT */}

        <div className="page-content">
          {renderPage()}

          <footer className="footer">
            <span>MediFed AI © 2026</span>
            <span>Federated healthcare intelligence</span>
            <span>Development environment</span>
          </footer>
        </div>

      </main>
    </div>
  );
}

// ========================================================
// REUSABLE COMPONENTS
// ========================================================

function formatNumber(value) {
  return String(value ?? 0).padStart(2, "0");
}

function WelcomeSection({
  eyebrow,
  title,
  description,
  onRefresh,
}) {
  return (
    <section className="welcome-row">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h2>{title}</h2>
        <p className="subheading">{description}</p>
      </div>

      {onRefresh && (
        <button
          className="refresh-button"
          onClick={onRefresh}
        >
          <RefreshCw size={15} />
          Refresh status
        </button>
      )}
    </section>
  );
}

function MetricCard({
  icon: Icon,
  label,
  value,
  detail,
  color,
}) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${color}`}>
        <Icon size={21} />
      </div>

      <p className="metric-label">{label}</p>
      <h3>{value}</h3>
      <p className="metric-change">{detail}</p>
    </div>
  );
}

function PanelHeader({
  title,
  description,
  chip,
}) {
  return (
    <div className="panel-header">
      <div>
        <h3>{title}</h3>
        <p>{description}</p>
      </div>

      {chip && (
        <span className="period-chip">{chip}</span>
      )}
    </div>
  );
}

function HospitalCard({
  hospital,
  index,
  submitted,
}) {
  return (
    <div className="hospital-monitor-card">
      <div
        className={`hospital-avatar ${
          hospitalColors[index % hospitalColors.length]
        }`}
      >
        H{index + 1}
      </div>

      <h3>{hospital.replaceAll("_", " ")}</h3>

      <p>Hospital ID: {hospital}</p>

      <span
        className={`monitor-status ${
          submitted ? "submitted" : "registered"
        }`}
      >
        {submitted ? "Update submitted" : "Awaiting update"}
      </span>
    </div>
  );
}

function HospitalSummary({
  hospitals,
  participating,
}) {
  return (
    <div className="panel network-panel">
      <PanelHeader
        title="Hospital network"
        description="Registered coordinator nodes"
      />

      <div className="hospital-list">
        {hospitals.map((hospital, index) => {
          const submitted = participating.includes(hospital);

          return (
            <div className="hospital-list-item" key={hospital}>
              <div
                className={`hospital-avatar ${
                  hospitalColors[index % hospitalColors.length]
                }`}
              >
                H{index + 1}
              </div>

              <div>
                <strong>{hospital.replaceAll("_", " ")}</strong>
                <p>Federated client</p>
              </div>

              <span
                className={
                  submitted
                    ? "demo-label participating"
                    : "demo-label"
                }
              >
                {submitted ? "Submitted" : "Registered"}
              </span>
            </div>
          );
        })}

        {hospitals.length === 0 && (
          <EmptyState message="No hospital data available." />
        )}
      </div>

      <p className="chart-note">
        Registration does not confirm that a client is online.
      </p>
    </div>
  );
}

function ParticipationChart({
  data,
  totalHospitals,
}) {
  if (data.length === 0) {
    return (
      <EmptyState message="No completed aggregation rounds available yet." />
    );
  }

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data}>
          <defs>
            <linearGradient
              id="participationGradient"
              x1="0"
              y1="0"
              x2="0"
              y2="1"
            >
              <stop
                offset="0%"
                stopColor="#5687f5"
                stopOpacity={0.25}
              />
              <stop
                offset="95%"
                stopColor="#5687f5"
                stopOpacity={0}
              />
            </linearGradient>
          </defs>

          <CartesianGrid
            stroke="#e9edf5"
            strokeDasharray="4 4"
            vertical={false}
          />

          <XAxis
            dataKey="round"
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#8993a7", fontSize: 12 }}
          />

          <YAxis
            domain={[0, Math.max(totalHospitals, 1)]}
            allowDecimals={false}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#8993a7", fontSize: 12 }}
          />

          <Tooltip
            formatter={(value) => [
              `${value} hospitals`,
              "Participants",
            ]}
          />

          <Area
            type="monotone"
            dataKey="participatingHospitals"
            stroke="#5687f5"
            strokeWidth={3}
            fill="url(#participationGradient)"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

function TrainingProgress({
  completed,
  total,
  progress,
  finished,
}) {
  return (
    <section className="panel">
      <PanelHeader
        title="Training progress"
        description="Coordinator aggregation progress"
      />

      <div className="progress-information">
        <strong>{Math.round(progress)}%</strong>

        <span>
          {completed} of {total} rounds completed
        </span>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuenow={Math.round(progress)}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div
          className="progress-fill"
          style={{ width: `${progress}%` }}
        />
      </div>

      <p className="chart-note">
        {finished
          ? "All configured training rounds are complete."
          : "Progress is based on completed coordinator aggregations."}
      </p>
    </section>
  );
}

function SecurityOverview() {
  return (
    <section className="panel">
      <PanelHeader
        title="Security overview"
        description="Implemented and experimental components"
      />

      <SecurityRow
        title="JWT authentication"
        detail="Hospital API authentication"
        status="Configured"
      />

      <SecurityRow
        title="HTTPS / TLS"
        detail="Local development certificate"
        status="Development"
      />

      <SecurityRow
        title="Secure aggregation"
        detail="Pairwise masking prototype"
        status="Experimental"
      />

      <SecurityRow
        title="Differential privacy"
        detail="Separate DP training experiment"
        status="Experimental"
      />
    </section>
  );
}

function SecurityRow({
  title,
  detail,
  status,
}) {
  return (
    <div className="security-row">
      <div className="security-row-icon">
        <ShieldCheck size={18} />
      </div>

      <div className="security-row-text">
        <strong>{title}</strong>
        <p>{detail}</p>
      </div>

      <span className="security-status">{status}</span>
    </div>
  );
}

function ModuleRow({
  icon: Icon,
  title,
  detail,
}) {
  return (
    <div className="module-row">
      <div className="module-icon blue">
        <Icon size={18} />
      </div>

      <div>
        <strong>{title}</strong>
        <p>{detail}</p>
      </div>
    </div>
  );
}

function RoundHistory({
  history,
}) {
  if (history.length === 0) {
    return (
      <EmptyState message="No completed aggregation rounds available." />
    );
  }

  return (
    <div>
      {history.map((item) => (
        <div className="security-row" key={item.round}>
          <div className="security-row-icon">
            <CheckCircle2 size={18} />
          </div>

          <div className="security-row-text">
            <strong>{item.round}</strong>
            <p>
              {item.participatingHospitals} participating hospitals
            </p>
          </div>

          <span className="security-status">
            {item.aggregation}
          </span>
        </div>
      ))}
    </div>
  );
}

function ApiEndpoint({
  method,
  path,
  description,
}) {
  return (
    <div className="security-row">
      <div className="security-row-icon">
        <Server size={17} />
      </div>

      <div className="security-row-text">
        <strong>
          {method} {path}
        </strong>
        <p>{description}</p>
      </div>

      <span className="security-status">{method}</span>
    </div>
  );
}

function SettingRow({
  label,
  value,
}) {
  return (
    <div className="security-row">
      <div className="security-row-text">
        <strong>{label}</strong>
      </div>

      <span className="security-status">{value}</span>
    </div>
  );
}

function CoordinatorInformation({
  data,
}) {
  return (
    <section className="panel">
      <PanelHeader
        title="Coordinator information"
        description="Live information returned by FastAPI"
      />

      <SettingRow
        label="Project"
        value={data?.project ?? "Unavailable"}
      />

      <SettingRow
        label="Service"
        value={data?.service ?? "Unavailable"}
      />

      <SettingRow
        label="Coordinator status"
        value={data?.status ?? "Unavailable"}
      />

      <SettingRow
        label="Aggregation method"
        value={data?.aggregation_method ?? "Unavailable"}
      />
    </section>
  );
}

function EmptyState({
  message,
}) {
  return (
    <div className="empty-state">
      {message}
    </div>
  );
}

function AdminLogin({ onLogin, error, loading }) {
  const [secret, setSecret] = useState("");
  const [showSecret, setShowSecret] = useState(false);

  const handleSubmit = (event) => {
    event.preventDefault();
    if (!secret.trim() || loading) return;
    onLogin(secret);
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "24px",
        background: "#f3f6fc",
        fontFamily: "Inter, Arial, sans-serif",
      }}
    >
      <div
        style={{
          width: "100%",
          maxWidth: "420px",
          padding: "36px",
          borderRadius: "18px",
          background: "#ffffff",
          boxShadow: "0 15px 50px rgba(30, 50, 90, 0.10)",
        }}
      >
        <div
          style={{
            width: "52px",
            height: "52px",
            display: "grid",
            placeItems: "center",
            borderRadius: "14px",
            background: "#eaf0ff",
            color: "#4169e1",
            marginBottom: "22px",
          }}
        >
          <LockKeyhole size={25} />
        </div>

        <p
          style={{
            color: "#5276d9",
            fontSize: "12px",
            fontWeight: 700,
            letterSpacing: "1.5px",
          }}
        >
          MEDIFED AI
        </p>

        <h1 style={{ fontSize: "27px", marginBottom: "8px" }}>
          Administrator login
        </h1>

        <p style={{ color: "#697386", lineHeight: 1.6 }}>
          Authenticate to access the federated healthcare dashboard.
        </p>

        <form onSubmit={handleSubmit}>
          <label
            htmlFor="admin-secret"
            style={{
              display: "block",
              marginTop: "26px",
              marginBottom: "9px",
              fontWeight: 600,
              fontSize: "14px",
            }}
          >
            Administrator secret
          </label>

          <input
            id="admin-secret"
            type={showSecret ? "text" : "password"}
            value={secret}
            onChange={(event) => setSecret(event.target.value)}
            placeholder="Enter your administrator secret"
            autoComplete="current-password"
            required
            style={{
              width: "100%",
              boxSizing: "border-box",
              padding: "14px",
              border: "1px solid #dce2ec",
              borderRadius: "9px",
              fontSize: "14px",
              outlineColor: "#5276d9",
            }}
          />

          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: "8px",
              marginTop: "12px",
              fontSize: "13px",
              color: "#697386",
            }}
          >
            <input
              type="checkbox"
              checked={showSecret}
              onChange={(event) => setShowSecret(event.target.checked)}
            />
            Show secret
          </label>

          {error && (
            <p
              role="alert"
              style={{
                color: "#c62828",
                fontSize: "13px",
                marginTop: "15px",
              }}
            >
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={loading || !secret.trim()}
            style={{
              width: "100%",
              marginTop: "24px",
              padding: "14px",
              border: "none",
              borderRadius: "9px",
              background: "#4169e1",
              color: "#ffffff",
              fontWeight: 700,
              cursor: loading ? "wait" : "pointer",
              opacity: loading || !secret.trim() ? 0.65 : 1,
            }}
          >
            {loading ? "Authenticating..." : "Sign in securely"}
          </button>
        </form>

        <p
          style={{
            marginTop: "24px",
            fontSize: "12px",
            color: "#8b95a7",
            textAlign: "center",
          }}
        >
          Protected administrator access · HTTPS
        </p>
      </div>
    </div>
  );
}

export default App;
