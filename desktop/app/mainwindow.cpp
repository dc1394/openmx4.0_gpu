// SPDX-License-Identifier: GPL-3.0-or-later
#include "mainwindow.hpp"
#include "resultfiles.hpp"
#include "session.hpp"
#include <QAction>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDir>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QElapsedTimer>
#include <QJsonDocument>
#include <QJsonArray>
#include <QSet>
#include <QJsonObject>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFutureWatcher>
#include <QGroupBox>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenuBar>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStatusBar>
#include <QSettings>
#include <QTemporaryDir>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextCursor>
#include <QToolBar>
#include <QToolBox>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>
#include <fstream>
#include <map>
#include <limits>
#include <openmx/desktop/species_defaults.hpp>
#include <openmx/desktop/surface.hpp>
#include <set>
#include <sstream>
#include <tuple>
#include <algorithm>

using namespace openmx::desktop;
namespace {
QString readText(const QString &path, qint64 max = 16000000) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly) || f.size() > max)
    throw std::runtime_error("Cannot open file, or file is too large.");
  return QString::fromUtf8(f.readAll());
}
void writeFile(const QString &path, const QByteArray &bytes) {
  QSaveFile f(path);
  if (!f.open(QIODevice::WriteOnly) || f.write(bytes) != bytes.size() ||
      !f.commit())
    throw std::runtime_error("Cannot save file.");
}
QWidget *makeScroll(QWidget *content) {
  auto *s = new QScrollArea;
  s->setWidget(content);
  s->setWidgetResizable(true);
  s->setFrameShape(QFrame::NoFrame);
  return s;
}
QStringList nonempty(const QString &text) {
  QStringList rows;
  for (const auto &l : text.split('\n'))
    if (!tokens(l.toStdString()).empty())
      rows << l;
  return rows;
}
QString scalarText(QWidget *w) {
  if (auto *c = qobject_cast<QComboBox *>(w))
    return c->currentText();
  if (auto *b = qobject_cast<QCheckBox *>(w))
    return b->isChecked() ? "on" : "off";
  return qobject_cast<QLineEdit *>(w)->text();
}
bool on(const std::string &s) {
  auto t = openmx::desktop::lower(s);
  return t == "on" || t == "yes" || t == "true" || t == "1";
}
QTableWidgetItem *item(const QString &s) { return new QTableWidgetItem(s); }
QString tableText(QTableWidget *table, int r, int c) {
  auto *v = table->item(r, c);
  return v ? v->text().trimmed() : QString();
}
} // namespace
MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent), runner_(this) {
  resize(1540, 960);
  setWindowTitle(QString::fromUtf8("OpenMX Desktop — Windows 開発版"));
  outputDirectory_ = QSettings().value("calculation/outputDirectory").toString();
  buildUi();
  runner_.output = [this](const QString &text) { appendLog(text); };
  runner_.cudaConfirmed = [this](const QString &status) {
    waitingForCuda_ = false;
    consoleGpu_->setText(status);
  };
  runner_.trajectoryReady = [this](TrajectorySnapshot trajectory, FrameSnapshot latest) {
    const bool first = !trajectory_;
    trajectory_ = std::move(trajectory);
    latestFrame_ = std::move(latest);
    QSignalBlocker guard(frames_);
    frames_->setRange(0, int(trajectory_->size()) - 1);
    if (first || follow_->isChecked()) {
      frames_->setValue(frames_->maximum());
      displayFrame(*latestFrame_, frames_->value());
      if (first) structureView_->resetView();
    }
  };
  runner_.finished = [this](int code, bool stopped, bool complete) {
    if (waitingForCuda_) {
      consoleGpu_->setText(QStringLiteral("GPU対角化 未確認（gpusolver）"));
      waitingForCuda_ = false;
    }
    stop_->setEnabled(false);
    updateRuntimeStatus();
    appendLog(QString::fromUtf8("\n計算プロセス終了: ") +
              QString::number(code) +
              (stopped ? QString::fromUtf8("（停止しました）") : QString()));
    status_->setText(runner_.resultMessage());
    if (!runner_.directory().isEmpty()) {
      scanResults(runner_.directory(), runner_.systemName());
      if (QDir(runner_.directory()) == QDir(outputDirectory_)) rememberCalculation(runner_.directory());
    }
    if (!stopped && trajectory_ && trajectory_->size() > 0) {
      frames_->setValue(frames_->maximum());
      views_->setCurrentWidget(structurePage_);
    }
    if (complete && !stopped) {
      if (runWantsOrbitals_ && orbitalChoice_->count()) orbitalChoice_->setCurrentIndex(0);
      const auto metadata =
          runner_.directory() + "/" + runner_.systemName() + ".Dos.val";
      if (QFileInfo::exists(metadata))
        generateDos(metadata);
    }
    if (!postProcess_) outputLock_.reset();
    updateRuntimeStatus();
  };
  connect(&animation_, &QTimer::timeout, this, [this] {
    if (frames_->maximum() > 0) {
      follow_->setChecked(false);
      frames_->setValue(
          frames_->value() >= frames_->maximum() ? 0 : frames_->value() + 1);
    }
  });
  animation_.setInterval(100);
  parseDelay_.setSingleShot(true);
  parseDelay_.setInterval(450);
  connect(&parseDelay_, &QTimer::timeout, this, [this] { updateFromText(); });
  connect(raw_, &QPlainTextEdit::textChanged, this, [this] {
    if (!updating_) {
      modified_ = true;
      geometryValid_ = false;
      if (!trajectory_) structureView_->setStructure({}, false);
      parseDelay_.start();
      updateRuntimeStatus();
    }
  });
  const auto args = QCoreApplication::arguments();
  const bool reopen = args.size() == 1 || (args.value(1) == "--verify-calculation" && args.value(2) == "--resume");
  if (reopen && restoreCalculation(QSettings().value("calculation/lastResults", outputDirectory_).toString())) return;
  const auto examples =
      QCoreApplication::applicationDirPath() + "/examples/Methane.dat";
  if (QFileInfo::exists(examples))
    openInput(examples);
  else
    updateRuntimeStatus();
}
MainWindow::~MainWindow() {
  if (cubeReadCancel_) cubeReadCancel_->store(true);
  if (moPane_.task) moPane_.task->store(true);
  if (fsPane_.task) fsPane_.task->store(true);
}
void MainWindow::showError(const QString &text) {
  status_->setText(text);
  if (QCoreApplication::arguments().value(1) == "--verify-calculation") {
    qWarning("%s", qPrintable(text));
    return;
  }
  QMessageBox::warning(this, QString::fromUtf8("OpenMX Desktop"), text);
}
void MainWindow::showConsole() {
  if (consoleWindow_->isMinimized()) consoleWindow_->showNormal();
  else consoleWindow_->show();
  consoleView_->moveCursor(QTextCursor::End);
  consoleWindow_->raise();
  consoleWindow_->activateWindow();
}
void MainWindow::appendLog(const QString &text) {
  auto *scroll = consoleView_->verticalScrollBar();
  const bool atEnd = !consoleView_->textCursor().hasSelection() && scroll->value() >= scroll->maximum();
  QTextCursor cursor(log_->document());
  cursor.movePosition(QTextCursor::End);
  cursor.insertText(text);
  log_->setTextCursor(cursor);
  if (atEnd && consoleWindow_->isVisible()) consoleView_->moveCursor(QTextCursor::End);
}
QLineEdit *MainWindow::addText(QFormLayout *form, const QString &key,
                               const QString &label, const QString &fallback) {
  auto *field = new QLineEdit;
  field->setPlaceholderText(fallback);
  fields_[key] = field;
  defaults_[key] = fallback;
  form->addRow(label, field);
  connect(field, &QLineEdit::editingFinished, this, [this, key, field] {
    if (!updating_ && !field->text().trimmed().isEmpty())
      editScalar(key, field->text().trimmed());
  });
  return field;
}
QComboBox *MainWindow::addChoice(QFormLayout *form, const QString &key,
                                 const QString &label,
                                 const QStringList &choices,
                                 const QString &fallback) {
  auto *field = new QComboBox;
  field->addItems(choices);
  field->setEditable(true);
  fields_[key] = field;
  defaults_[key] = fallback;
  form->addRow(label, field);
  connect(field, qOverload<int>(&QComboBox::activated), this,
          [this, key, field] {
            if (!updating_)
              editScalar(key, field->currentText());
          });
  connect(field->lineEdit(), &QLineEdit::editingFinished, this,
          [this, key, field] {
            if (!updating_ && !field->currentText().isEmpty())
              editScalar(key, field->currentText());
          });
  return field;
}
QCheckBox *MainWindow::addCheck(QFormLayout *form, const QString &key,
                                const QString &label) {
  auto *field = new QCheckBox;
  fields_[key] = field;
  defaults_[key] = "off";
  form->addRow(label, field);
  connect(field, &QCheckBox::toggled, this, [this, key](bool checked) {
    if (!updating_)
      editScalar(key, checked ? "on" : "off");
  });
  return field;
}
QWidget *MainWindow::blockEditor(const QString &key, const QString &label) {
  auto *group = new QGroupBox(label);
  auto *layout = new QVBoxLayout(group);
  auto *text = new QPlainTextEdit;
  text->setMaximumHeight(140);
  text->setFont(QFont("Consolas", 10));
  auto *apply = new QPushButton(QString::fromUtf8("入力へ反映"));
  layout->addWidget(text);
  layout->addWidget(apply);
  blocks_[key] = text;
  connect(apply, &QPushButton::clicked, this,
          [this, key, text] { applyBlock(key, text); });
  return group;
}
void MainWindow::buildUi() {
  setStyleSheet("QMainWindow{background:#edf1f6} "
                "QToolBar{background:#fff;spacing:8px;padding:7px;border-"
                "bottom:1px solid #dce2eb} "
                "QGroupBox{font-weight:600;margin-top:12px;padding-top:8px} "
                "QGroupBox::title{subcontrol-origin:margin;left:8px} "
                "QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{min-height:24px} "
                "QPushButton{padding:5px 10px} QTabBar::tab{padding:8px 14px} "
                "QTableWidget{gridline-color:#e2e7ef} ");
  auto *file = menuBar()->addMenu(QString::fromUtf8("ファイル"));
  auto *open = file->addAction(QString::fromUtf8("OpenMX入力を開く…"));
  open->setShortcut(QKeySequence::Open);
  connect(open, &QAction::triggered, this, [this] {
    auto p = QFileDialog::getOpenFileName(this, QString::fromUtf8("OpenMX入力"),
                                          {}, "OpenMX・CIF (*.dat *.cif);;OpenMX (*.dat);;CIF (*.cif);;All files (*)");
    if (!p.isEmpty())
      openInput(p);
  });
  connect(file->addAction(QStringLiteral("CIFからOpenMX入力を新規作成…")), &QAction::triggered, this, [this] {
    const auto path = QFileDialog::getOpenFileName(this, QStringLiteral("結晶構造を開く"), {}, "CIF (*.cif)");
    if (!path.isEmpty()) newCifInput(path);
  });
  connect(file->addAction(QString::fromUtf8("CIF・XYZから構造を取り込む…")),
          &QAction::triggered, this, [this] { importStructure(); });
  auto *save = file->addAction(QString::fromUtf8("入力を保存"));
  save->setShortcut(QKeySequence::Save);
  connect(save, &QAction::triggered, this, [this] { saveInput(); });
  connect(file->addAction(QString::fromUtf8("名前を付けて入力を保存…")),
          &QAction::triggered, this, [this] { saveInput(true); });
  file->addSeparator();
  connect(file->addAction(QString::fromUtf8("表示中の構造をXYZで保存…")),
          &QAction::triggered, this, [this] { exportStructure(false); });
  connect(file->addAction(QString::fromUtf8("表示中の構造をCIFで保存…")),
          &QAction::triggered, this, [this] { exportStructure(true); });
  auto *examples = file->addMenu(QString::fromUtf8("計算例"));
  const std::pair<const char *, const char *> samples[] = {
    {"メタン：SCF", "Methane.dat"}, {"水：構造最適化", "H2O.dat"},
    {"水：NVE分子動力学", "H2O_NVE.dat"}, {"水：NVT分子動力学", "H2O_NVT.dat"},
    {"シリコン：NPT分子動力学", "Si_NPT.dat"},
    {"fcc Ca：バンド・DOS・フェルミ面", "Ca_spectra.dat"}};
  for (auto [label, name] : samples)
    connect(examples->addAction(QString::fromUtf8(label)), &QAction::triggered, this, [this, name] {
      openInput(QCoreApplication::applicationDirPath() + "/examples/" + name);
    });
  if (QFileInfo::exists(QCoreApplication::applicationDirPath()+"/runtime/cuda-candidate.json"))
    connect(file->addAction(QString::fromUtf8("CUDAの実機検証…")), &QAction::triggered, this, [this] {
      if (runner_.running()) { showError(QString::fromUtf8("実行中の計算が終わってからGPUを検証してください。")); return; }
      auto *check = new QProcess(this);
      connect(check,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),this,[this,check](int,QProcess::ExitStatus){
        runner_.reloadManifest(); updateRuntimeStatus(); check->deleteLater();
      });
      connect(check,&QProcess::errorOccurred,this,[this,check](QProcess::ProcessError error){
        if(error==QProcess::FailedToStart){ showError(check->errorString()); check->deleteLater(); }
      });
      check->start(QCoreApplication::applicationFilePath(),{"--check-cuda"});
    });
  connect(file->addAction(QStringLiteral("計算結果の保存先を変更…")), &QAction::triggered, this,
          [this]{ chooseOutputDirectory(); });
  auto *result = menuBar()->addMenu(QString::fromUtf8("結果"));
  connect(result->addAction(QString::fromUtf8("DOS・PDOSを生成…")),
          &QAction::triggered, this, [this] { generateDos(); });
  connect(result->addAction(QString::fromUtf8("結果ファイルを開く…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getOpenFileName(
                this, QString::fromUtf8("計算結果"), resultsDir_,
                "OpenMX results (*.Band *.md *.xyz *.cube *.cub *.cube.bin *.frmsf "
                "*.Gaussian *.Tetrahedron *.Histgram);;All files (*)");
            if (!p.isEmpty())
              openResult(p);
          });
  connect(result->addAction(QString::fromUtf8("結果フォルダーを開く…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getExistingDirectory(
                this, QString::fromUtf8("結果フォルダー"), resultsDir_);
            if (!p.isEmpty())
              openResultsDirectory(p);
          });
  connect(result->addAction(QString::fromUtf8("3D表示をPNGで保存…")),
          &QAction::triggered, this, [this] {
            auto p = QFileDialog::getSaveFileName(
                this, QString::fromUtf8("3D画像"), {}, "PNG (*.png)");
            auto *view = views_->currentWidget() == orbitalPage_ ? moPane_.view :
                         views_->currentWidget() == fermiPage_ ? fsPane_.view : structureView_;
            if (!p.isEmpty() && !view->grab().save(p))
              showError(QString::fromUtf8("画像を保存できません。"));
          });
  auto *viewMenu = menuBar()->addMenu(QStringLiteral("表示"));
  consoleAction_ = viewMenu->addAction(QStringLiteral("計算コンソールを表示"));
  consoleAction_->setShortcut(QKeySequence(QStringLiteral("Ctrl+Shift+L")));
  connect(consoleAction_, &QAction::triggered, this, &MainWindow::showConsole);
  auto *help = menuBar()->addMenu(QString::fromUtf8("情報"));
  connect(help->addAction(QString::fromUtf8("このビルドの状態")),
          &QAction::triggered, this, [this] {
            const auto problem = runner_.runtimeProblem(backend_->currentIndex() == 1, ranks_->value());
            QMessageBox::information(this, "OpenMX Desktop",
                QStringLiteral("OpenMX Desktop Windows x64\n") +
                (problem.isEmpty() ? QStringLiteral("選択した計算本体を利用できます。") : problem) +
                QStringLiteral("\nGPL-3.0-or-later"));
          });
  auto *toolbar = addToolBar(QString::fromUtf8("計算"));
  toolbar->setMovable(false);
  viewMenu->addAction(toolbar->toggleViewAction());
  toolbar->addAction(open);
  toolbar->addAction(save);
  toolbar->addSeparator();
  backend_ = new QComboBox;
  backend_->addItems({"CPU", "NVIDIA CUDA"});
  toolbar->addWidget(backend_);
  toolbar->addWidget(new QLabel(" MPI "));
  ranks_ = new QSpinBox;
  ranks_->setRange(1, 4096);
  ranks_->setValue(1);
  toolbar->addWidget(ranks_);
  toolbar->addWidget(new QLabel(" OpenMP "));
  threads_ = new QSpinBox;
  threads_->setRange(1, 1024);
  threads_->setValue(8);
  toolbar->addWidget(threads_);
  toolbar->addWidget(new QLabel(" GPU IDs "));
  devices_ = new QLineEdit("0");
  devices_->setMaximumWidth(100);
  toolbar->addWidget(devices_);
  run_ = new QPushButton(QString::fromUtf8("計算開始"));
  if (!outputDirectory_.isEmpty()) run_->setToolTip(QDir::toNativeSeparators(outputDirectory_));
  stop_ = new QPushButton(QString::fromUtf8("停止"));
  stop_->setEnabled(false);
  resume_ = new QPushButton(QStringLiteral("続きから計算"));
  resume_->setEnabled(false);
  connect(resume_, &QPushButton::clicked, this, [this]{ run(true); });
  toolbar->addWidget(run_);
  toolbar->addWidget(resume_);
  toolbar->addWidget(stop_);
  toolbar->addAction(consoleAction_);
  connect(run_, &QPushButton::clicked, this, [this] { run(); });
  connect(stop_, &QPushButton::clicked, this, [this] {
    runner_.stop();
    if (postProcess_) {
      if (postProcess_->state() == QProcess::NotRunning) postProcess_.clear();
      else postProcess_->kill();
    }
  });
  connect(backend_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
    updateSolverChoices();
    if (raw_ && !raw_->toPlainText().isEmpty())
      editScalar("scf.eigen.lib", defaults_.value("scf.eigen.lib"));
    else
      updateRuntimeStatus();
  });
  connect(ranks_, qOverload<int>(&QSpinBox::valueChanged), this,
          [this] { updateRuntimeStatus(); });
  connect(devices_, &QLineEdit::textChanged, this, [this] { updateRuntimeStatus(); });
  auto *central = new QWidget;
  auto *layout = new QVBoxLayout(central);
  layout->setContentsMargins(10, 8, 10, 8);
  runtime_ = new QLabel;
  runtime_->setWordWrap(true);
  runtime_->setStyleSheet("background:#fff1d2;color:#70531e;padding:9px;border:"
                          "1px solid #ebd5a4;border-radius:4px");
  layout->addWidget(runtime_);
  auto *split = new QSplitter;
  layout->addWidget(split, 1);
  auto *settings = new QTabWidget;
  settings->setMinimumWidth(390);
  settings->setMaximumWidth(760);
  split->addWidget(settings);
  auto *options = new QWidget;
  auto *optLayout = new QVBoxLayout(options);
  auto *toolbox = new QToolBox;
  optLayout->addWidget(toolbox);
  auto *scf = new QWidget;
  auto *scfLayout = new QVBoxLayout(scf);
  auto *scfForm = new QFormLayout;
  scfLayout->addLayout(scfForm);
  addText(scfForm, "System.Name", QString::fromUtf8("計算名"), "openmx");
  addChoice(scfForm, "scf.XcType", QString::fromUtf8("交換相関"),
            {"GGA-PBE", "LDA", "LSDA-CA", "LSDA-PW", "HSE06", "PBE0"},
            "GGA-PBE");
  auto *potentialHint = new QLabel(QString::fromUtf8(
      "LDA/LSDA: CA、PBE/PBE0/HSE06: PBEの擬ポテンシャルへ自動切り替え"));
  potentialHint->setWordWrap(true);
  scfForm->addRow(potentialHint);
  addChoice(scfForm, "scf.SpinPolarization",
            QString::fromUtf8("磁性（off / on / NC）"), {"off", "on", "NC"},
            "off");
  addCheck(scfForm, "scf.SpinOrbit.Coupling", "SOC");
  addCheck(scfForm, "scf.Hubbard.U", "DFT+U");
  addChoice(scfForm, "scf.Hubbard.Occupation",
            QString::fromUtf8("U占有数の定義"), {"dual", "on-site", "full"},
            "dual");
  addText(scfForm, "scf.energycutoff", "Cutoff (Ry)", "150");
  addText(scfForm, "scf.Kgrid", QString::fromUtf8("SCF kメッシュ"), "1 1 1");
  addChoice(scfForm, "scf.EigenvalueSolver", QString::fromUtf8("ソルバー"),
            {"Cluster", "Band", "DC", "DC-LNO", "Krylov"}, "Cluster");
  addChoice(
      scfForm, "scf.eigen.lib", QString::fromUtf8("対角化"),
      {}, default_eigen_library(false));
  updateSolverChoices();
  addChoice(scfForm, "level.of.stdout", QStringLiteral("コンソール出力レベル"),
            {"-1", "0", "1", "2", "3"}, "1");
  addText(scfForm, "scf.maxIter", QString::fromUtf8("最大SCF回数"), "100");
  addText(scfForm, "scf.criterion", QString::fromUtf8("SCF収束値 (Ha)"),
          "1e-6");
  addText(scfForm, "scf.ElectronicTemperature",
          QString::fromUtf8("電子温度 (K)"), "300");
  addChoice(scfForm, "scf.Mixing.Type", QString::fromUtf8("混合"),
            {"Rmm-Diis", "Rmm-Diisk", "Simple", "Kerker", "Gr-Pulay"},
            "Rmm-Diis");
  addText(scfForm, "scf.Init.Mixing.Weight", QString::fromUtf8("初期混合率"),
          "0.1");
  addText(scfForm, "scf.Mixing.History", QString::fromUtf8("混合履歴数"), "5");
  scfLayout->addWidget(
      blockEditor("Hubbard.U.values",
                  QString::fromUtf8("U値 (eV)：元素 s0 値 s1 値 p0 値 …")));
  hybridSettings_ = new QGroupBox(QString::fromUtf8("HSE06 / PBE0"));
  auto *hf = new QFormLayout(hybridSettings_);
  addText(hf, "scf.exx.alpha", QString::fromUtf8("厳密交換の割合"), "0.25");
  addText(hf, "scf.exx.omega", QString::fromUtf8("HSE遮蔽 ω (bohr⁻¹)"), "0.11");
  addText(hf, "scf.exx.outer.maxIter", QString::fromUtf8("最大外側反復"), "30");
  addText(hf, "scf.exx.outer.criterion", QString::fromUtf8("外側収束値 (Ha)"),
          "1e-6");
  addText(hf, "scf.exx.abf.pca", QString::fromUtf8("ABF PCA閾値"), "1e-4");
  scfLayout->addWidget(hybridSettings_);
  hybridSettings_->hide();
  scfLayout->addStretch();
  toolbox->addItem(makeScroll(scf), QString::fromUtf8("SCF・磁性・汎関数"));
  auto *dynamics = new QWidget;
  auto *dl = new QVBoxLayout(dynamics);
  auto *df = new QFormLayout;
  dl->addLayout(df);
  addChoice(df, "MD.Type", QString::fromUtf8("計算の種類"),
            {"NOMD",     "Opt",          "EF",        "BFGS",      "RF",
             "DIIS",     "Opt_LBFGS",    "OptC1",     "OptC2",     "OptC3",
             "OptC4",    "OptC5",        "OptC6",     "OptC7",     "RFC1",
             "RFC2",     "RFC3",         "RFC4",      "RFC5",      "RFC6",
             "RFC7",     "NVE",          "NVT_NH",    "NVT_VS",    "NVT_VS2",
             "NVT_VS4",  "NVT_Langevin", "NPT_NH_PR", "NPT_NH_WV", "NPT_VS_PR",
             "NPT_VS_WV"},
            "NOMD");
  addText(df, "MD.maxIter", QString::fromUtf8("最大ステップ数"), "1");
  addText(df, "MD.TimeStep", QString::fromUtf8("時間刻み (fs)"), "0.5");
  addText(df, "MD.Opt.criterion", QString::fromUtf8("力の収束値 (Ha/bohr)"),
          "0.0003");
  addCheck(df, "scf.stress.tensor", QString::fromUtf8("応力テンソル"));
  addText(df, "NH.Mass.HeatBath", QString::fromUtf8("熱浴の質量（入力値）"),
          "20");
  addText(df, "NPT.Mass.Barostat",
          QString::fromUtf8("バロスタット質量（入力値）"), "0");
  dl->addWidget(blockEditor(
      "MD.TempControl",
      QString::fromUtf8(
          "温度スケジュール：NH/Langevinは step K、VSは step 間隔 K 比率")));
  dl->addWidget(blockEditor("MD.CellPressureControl",
                            QString::fromUtf8("圧力スケジュール：step GPa")));
  dl->addWidget(
      blockEditor("MD.Fixed.Cell.Vectors",
                  QString::fromUtf8("格子ベクトルの拘束（OpenMX形式）")));
  dl->addWidget(new QLabel(
      QString::fromUtf8("原子ごとの固定軸は「構造」タブで設定します。\nNOMD: "
                        "SCF、Opt/RF等: 構造最適化、OptC/RFC: 格子最適化")));
  dl->addStretch();
  toolbox->addItem(makeScroll(dynamics),
                   QString::fromUtf8("構造最適化・第一原理MD"));
  auto *outputs = new QWidget;
  auto *ol = new QVBoxLayout(outputs);
  auto group = [ol](const QString &title) {
    auto *box = new QGroupBox(title);
    ol->addWidget(box);
    return new QFormLayout(box);
  };
  auto *bands = group(QStringLiteral("バンド分散"));
  addCheck(bands, "Band.dispersion", QStringLiteral("バンド分散を出力"));
  pathSummary_ = new QLabel;
  pathSummary_->setWordWrap(true);
  bands->addRow(QStringLiteral("k点経路"), pathSummary_);
  auto *pathButton = new QPushButton(QStringLiteral("k点経路を編集…"));
  bands->addRow(pathButton);
  connect(pathButton, &QPushButton::clicked, this, [this]{ editBandPath(); });
  auto *dosForm = group(QStringLiteral("状態密度（DOS・PDOS）"));
  addCheck(dosForm, "Dos.fileout", QStringLiteral("DOS・原子／軌道別PDOSを出力"));
  addCheck(dosForm, "DosGauss.fileout", QStringLiteral("Gaussian DOSを計算中に積算"));
  addText(dosForm, "Dos.Erange", QStringLiteral("エネルギー範囲（EF基準、eV）"), "-20 20");
  addText(dosForm, "DosGauss.Width", QStringLiteral("積算用Gaussian幅（eV）"), "0.2");
  addText(dosForm, "DosGauss.Num.Mesh", QStringLiteral("積算エネルギー分割数"), "200");
  dosWidth_ = new QDoubleSpinBox;
  dosWidth_->setRange(.001, 10);
  dosWidth_->setDecimals(4);
  dosWidth_->setValue(.1);
  dosWidth_->setSuffix(" eV");
  dosForm->addRow(QStringLiteral("後処理のGaussian幅"), dosWidth_);
  pdosAtoms_ = new QLineEdit;
  pdosAtoms_->setPlaceholderText(QStringLiteral("空欄は全原子、例：1 2 5"));
  dosForm->addRow(QStringLiteral("PDOSの原子番号"), pdosAtoms_);
  auto *orbitalSettings = new QWidget;
  auto *orbitalLayout = new QVBoxLayout(orbitalSettings);
  auto *fermiSettings = new QWidget;
  auto *fermiLayout = new QVBoxLayout(fermiSettings);
  auto *surfaceForm = new QFormLayout;
  fermiLayout->addLayout(surfaceForm);
  addCheck(surfaceForm, "FermiSurfer.fileout", QStringLiteral("FermiSurfer形式（.frmsf）を出力"));
  addText(surfaceForm, "Dos.Kgrid", QStringLiteral("DOS・フェルミ面共通のkメッシュ"), "");
  auto *dosMesh = qobject_cast<QLineEdit *>(fields_["Dos.Kgrid"]);
  auto *meshCopy = new QLineEdit;
  dosForm->addRow(QStringLiteral("DOS・フェルミ面共通のkメッシュ"), meshCopy);
  connect(dosMesh, &QLineEdit::textChanged, meshCopy, &QLineEdit::setText);
  meshCopy->setPlaceholderText(QStringLiteral("空欄はSCFと同じ"));
  meshCopy->setObjectName("dosMeshCopy");
  connect(meshCopy, &QLineEdit::editingFinished, this, [this,meshCopy] {
    if (!updating_ && !meshCopy->text().trimmed().isEmpty()) editScalar("Dos.Kgrid", meshCopy->text().trimmed());
  });
  auto *orbitals = new QFormLayout;
  orbitalLayout->addLayout(orbitals);
  addCheck(orbitals, "MO.fileout", QStringLiteral("分子軌道をCube出力"));
  addText(orbitals, "num.HOMOs", QStringLiteral("出力する占有軌道数"), "3");
  addText(orbitals, "num.LUMOs", QStringLiteral("出力する非占有軌道数"), "3");
  orbitalLayout->addWidget(blockEditor("MO.kpoint", QStringLiteral("軌道のk点：kx ky kz")));
  ol->addStretch();
  orbitalLayout->addStretch();
  fermiLayout->addStretch();
  settings->addTab(options, QStringLiteral("設定"));
  settings->addTab(makeScroll(outputs), QStringLiteral("バンド・DOS"));
  settings->addTab(makeScroll(orbitalSettings), QStringLiteral("分子軌道"));
  settings->addTab(makeScroll(fermiSettings), QStringLiteral("フェルミ面"));
  auto *geometry = new QWidget;
  auto *gl = new QVBoxLayout(geometry);
  gl->addWidget(new QLabel(QString::fromUtf8(
      "原子座標・格子はÅで表示します。up/downは初期電子数です。")));
  species_ = new QTableWidget(0, 4);
  species_->setHorizontalHeaderLabels({"Species", "PAO basis", "VPS", "Mass"});
  species_->horizontalHeader()->setSectionResizeMode(
      QHeaderView::ResizeToContents);
  species_->setMaximumHeight(160);
  gl->addWidget(species_);
  auto *basisButtons = new QHBoxLayout;
  for (const auto &[name, quality] : {
           std::pair{"Quick", BasisQuality::Quick}, {"Standard", BasisQuality::Standard},
           {"Precise", BasisQuality::Precise}}) {
    auto *button = new QPushButton(QString::fromLatin1(name) + QStringLiteral("基底を適用"));
    basisButtons->addWidget(button);
    connect(button, &QPushButton::clicked, this, [this, quality] {
      try {
        Document d(raw_->toPlainText().toStdString());
        d.apply_bases(quality);
        replaceText(d.text());
      } catch (const std::exception &e) { showError(QString::fromUtf8(e.what())); }
    });
  }
  gl->addLayout(basisButtons);
  cell_ = new QTableWidget(3, 3);
  cell_->setHorizontalHeaderLabels({"x (Å)", "y (Å)", "z (Å)"});
  cell_->setVerticalHeaderLabels({"a₁", "a₂", "a₃"});
  cell_->setMaximumHeight(135);
  cell_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
  gl->addWidget(cell_);
  atoms_ = new QTableWidget(0, 15);
  atoms_->setHorizontalHeaderLabels({"#", "Species", "x (Å)", "y (Å)", "z (Å)",
                                     "up", "down", "θ spin", "φ spin",
                                     "θ orbital", "φ orbital", "NC constraint",
                                     "Fix X", "Fix Y", "Fix Z"});
  atoms_->horizontalHeader()->setSectionResizeMode(
      QHeaderView::ResizeToContents);
  gl->addWidget(atoms_, 1);
  auto *geometryButtons = new QHBoxLayout;
  gl->addLayout(geometryButtons);
  auto *apply = new QPushButton(QString::fromUtf8("構造を入力へ反映"));
  geometryButtons->addWidget(apply);
  connect(apply, &QPushButton::clicked, this, [this] { applyStructure(); });
  auto *add = new QPushButton(QString::fromUtf8("原子追加"));
  geometryButtons->addWidget(add);
  connect(add, &QPushButton::clicked, this, [this] {
    try {
      auto s = Document(raw_->toPlainText().toStdString()).structure();
      QStringList names;
      for (const auto &sp : s.species)
        names << QString::fromStdString(sp.name);
      bool ok = false;
      auto name = QInputDialog::getItem(this, QString::fromUtf8("原子追加"),
                                        "Species", names, 0, false, &ok);
      if (!ok)
        return;
      Atom a;
      for (const auto &old : s.atoms)
        if (QString::fromStdString(old.species) == name) {
          a = old;
          break;
        }
      a.position = {};
      s.atoms.push_back(a);
      populateStructure(s);
      status_->setText(QString::fromUtf8(
          "追加した原子の座標と電子数を編集し、構造を反映してください。"));
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  auto *remove = new QPushButton(QString::fromUtf8("選択原子を削除"));
  geometryButtons->addWidget(remove);
  connect(remove, &QPushButton::clicked, this, [this] {
    if (atoms_->currentRow() >= 0)
      atoms_->removeRow(atoms_->currentRow());
  });
  auto *repeat = new QPushButton(QString::fromUtf8("スーパーセル"));
  gl->addWidget(repeat);
  connect(repeat, &QPushButton::clicked, this, [this] {
    bool ok = false;
    auto text = QInputDialog::getText(this, QString::fromUtf8("スーパーセル"),
                                      QString::fromUtf8("a₁ a₂ a₃の繰り返し数"),
                                      QLineEdit::Normal, "2 2 2", &ok);
    if (!ok)
      return;
    try {
      const auto t = tokens(text.toStdString());
      if (t.size() != 3)
        throw std::runtime_error("Enter three positive integers.");
      std::array<int, 3> n{};
      for (std::size_t i = 0; i < 3; ++i) {
        double v = number(t[i]);
        if (v != std::floor(v) || v < 1 || v > 100)
          throw std::runtime_error("Invalid repeat count.");
        n[i] = int(v);
      }
      Document d(raw_->toPlainText().toStdString());
      d.set_structure(supercell(d.structure(), n));
      replaceText(d.text(), true);
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  settings->addTab(geometry, QString::fromUtf8("構造"));
  raw_ = new QPlainTextEdit;
  raw_->setFont(QFont("Consolas", 10));
  settings->addTab(raw_, QString::fromUtf8("入力テキスト"));
  views_ = new QTabWidget;
  split->addWidget(views_);
  split->setSizes({470, 1030});
  structurePage_ = new QWidget;
  auto *sl = new QVBoxLayout(structurePage_);
  sl->setContentsMargins(0, 0, 0, 0);
  structureView_ = new StructureView;
  sl->addWidget(structureView_, 1);
  auto *playback = new QHBoxLayout;
  auto *play = new QPushButton(QString::fromUtf8("再生 / 一時停止"));
  playback->addWidget(play);
  frames_ = new QSlider(Qt::Horizontal);
  frames_->setRange(0, 0);
  playback->addWidget(frames_, 1);
  follow_ = new QCheckBox(QString::fromUtf8("最新ステップ"));
  follow_->setChecked(true);
  playback->addWidget(follow_);
  auto *speed = new QSpinBox;
  speed->setRange(1, 60);
  speed->setValue(10);
  speed->setSuffix(" fps");
  playback->addWidget(speed);
  sl->addLayout(playback);
  frameInfo_ = new QLabel(QString::fromUtf8("入力構造"));
  sl->addWidget(frameInfo_);
  connect(play, &QPushButton::clicked, this, [this] {
    animation_.isActive() ? animation_.stop() : animation_.start();
  });
  connect(speed, qOverload<int>(&QSpinBox::valueChanged), this,
          [this](int fps) { animation_.setInterval(1000 / fps); });
  connect(frames_, &QSlider::valueChanged, this,
          [this](int i) { showFrame(i); });
  connect(frames_, &QSlider::sliderMoved, this,
          [this] { follow_->setChecked(false); });
  auto *displayButtons = new QHBoxLayout;
  auto *initial = new QPushButton(QString::fromUtf8("入力構造を表示"));
  displayButtons->addWidget(initial);
  connect(initial, &QPushButton::clicked, this, [this] {
    animation_.stop();
    structureView_->setStructure(inputStructure_, true);
    structureView_->resetView();
    frameInfo_->setText(QString::fromUtf8("入力構造"));
  });
  auto *adopt = new QPushButton(QString::fromUtf8("表示中の構造を入力に採用"));
  displayButtons->addWidget(adopt);
  connect(adopt, &QPushButton::clicked, this, [this] {
    try {
      Document d(raw_->toPlainText().toStdString());
      auto s = d.structure();
      const auto &displayed = structureView_->structure();
      if (s.atoms.size() != displayed.atoms.size())
        throw std::runtime_error(
            "The displayed atom count differs from the input.");
      for (std::size_t i = 0; i < s.atoms.size(); ++i) {
        if (s.atoms[i].element != displayed.atoms[i].element)
          throw std::runtime_error(
              "Displayed atom order differs from the input.");
        s.atoms[i].position = displayed.atoms[i].position;
      }
      s.cell = displayed.cell;
      s.periodic = displayed.periodic;
      d.set_structure(s);
      replaceText(d.text(), true);
    } catch (const std::exception &e) {
      showError(QString::fromUtf8(e.what()));
    }
  });
  sl->addLayout(displayButtons);
  views_->addTab(structurePage_, QStringLiteral("構造・軌跡"));
  orbitalPage_ = new QWidget;
  auto *moLayout = new QVBoxLayout(orbitalPage_);
  moPane_.view = new StructureView;
  moLayout->addWidget(moPane_.view, 1);
  auto *moRow = new QHBoxLayout;
  auto *moLabel = new QLabel(QStringLiteral("描画する軌道"));
  orbitalChoice_ = new QComboBox;
  orbitalChoice_->setObjectName("orbitalChoice");
  orbitalChoice_->setPlaceholderText(QStringLiteral("軌道を選択"));
  orbitalChoice_->setEnabled(false);
  moLabel->setBuddy(orbitalChoice_);
  moRow->addWidget(moLabel);
  moRow->addWidget(orbitalChoice_, 1);
  moLayout->addLayout(moRow);
  connect(orbitalChoice_, &QComboBox::currentIndexChanged, this, [this](int index) {
    if (index >= 0) selectOrbital(orbitalChoice_->itemData(index).toString());
  });
  auto *moTools = new QHBoxLayout;
  moTools->addWidget(new QLabel(QStringLiteral("等値面 |ψ|")));
  iso_ = new QDoubleSpinBox;
  iso_->setDecimals(6);
  iso_->setRange(.000001, 100);
  iso_->setSingleStep(.005);
  iso_->setValue(.03);
  moTools->addWidget(iso_);
  auto surfaceControls = [this](QVBoxLayout *layout, QHBoxLayout *row, SurfacePane &pane, bool orbital) {
    auto *render = new QPushButton(QStringLiteral("等値面を更新"));
    auto *cancel = new QPushButton(QStringLiteral("中断"));
    row->addWidget(render);
    row->addWidget(cancel);
    row->addStretch();
    connect(render, &QPushButton::clicked, this, [this,orbital] { generateSurface(orbital); });
    connect(cancel, &QPushButton::clicked, this, [this,orbital] {
      auto &task = orbital ? moPane_.task : fsPane_.task;
      if (task) task->store(true);
    });
    layout->addLayout(row);
    pane.info = new QLabel;
    pane.info->setWordWrap(true);
    layout->addWidget(pane.info);
  };
  surfaceControls(moLayout, moTools, moPane_, true);
  moPane_.info->setText(QStringLiteral("分子軌道を出力すると、HOMOを自動で表示します。"));
  views_->addTab(orbitalPage_, QStringLiteral("分子軌道"));
  fermiPage_ = new QWidget;
  auto *fsLayout = new QVBoxLayout(fermiPage_);
  fsPane_.view = new StructureView;
  fsLayout->addWidget(fsPane_.view, 1);
  auto *fsFiles = new QHBoxLayout;
  fsFiles->addWidget(new QLabel(QStringLiteral("フェルミ面ファイル")));
  fermiChoice_ = new QComboBox;
  fermiChoice_->setPlaceholderText(QStringLiteral(".frmsf を選択"));
  fermiChoice_->setEnabled(false);
  fsFiles->addWidget(fermiChoice_, 1);
  fsLayout->addLayout(fsFiles);
  connect(fermiChoice_, &QComboBox::currentIndexChanged, this, [this](int index) {
    if (index >= 0) loadFermi(fermiChoice_->itemData(index).toString());
  });
  auto *fsTools = new QHBoxLayout;
  fsTools->addWidget(new QLabel(QStringLiteral("バンド")));
  surfaceBand_ = new QSpinBox;
  surfaceBand_->setRange(1, 1);
  fsTools->addWidget(surfaceBand_);
  fsTools->addWidget(new QLabel(QStringLiteral("フェルミ準位のシフト")));
  fermiShift_ = new QDoubleSpinBox;
  fermiShift_->setDecimals(4);
  fermiShift_->setRange(-100, 100);
  fermiShift_->setSuffix(" eV");
  fsTools->addWidget(fermiShift_);
  firstBz_ = new QCheckBox(QStringLiteral("第一BZ"));
  firstBz_->setChecked(true);
  fsTools->addWidget(firstBz_);
  surfaceControls(fsLayout, fsTools, fsPane_, false);
  fsPane_.info->setText(QStringLiteral("バンドと等値面のエネルギーを選べます。"));
  views_->addTab(fermiPage_, QStringLiteral("フェルミ面"));
  connect(views_, &QTabWidget::currentChanged, this, [this] {
    if (views_->currentWidget() == bandPage_ && bandFile_.isEmpty() && !availableBand_.isEmpty())
      loadBand(availableBand_, false);
    if (views_->currentWidget() == fermiPage_ && fermiChoice_->count() && fermiChoice_->currentIndex() < 0)
      fermiChoice_->setCurrentIndex(0);
    if (views_->currentWidget() == orbitalPage_ && cubePath_.isEmpty() && orbitalChoice_->count() && orbitalChoice_->currentIndex() < 0)
      orbitalChoice_->setCurrentIndex(0);
  });
  const auto plotPage = [this](PlotView *&view, QListWidget *&legend,
                               bool dos) {
    auto *page = new QWidget;
    auto *pl = new QVBoxLayout(page);
    if (!dos) {
      auto *sourceRow = new QHBoxLayout;
      bandSource_ = new QComboBox;
      bandSource_->addItems({QStringLiteral("入力のk点経路"), QStringLiteral("結果ファイルのk点経路")});
      bandSource_->setEnabled(false);
      sourceRow->addWidget(bandSource_);
      auto *edit = new QPushButton(QStringLiteral("k点経路を編集…"));
      sourceRow->addWidget(edit);
      sourceRow->addStretch();
      pl->addLayout(sourceRow);
      bandInfo_ = new QLabel;
      bandInfo_->setTextFormat(Qt::PlainText);
      bandInfo_->setWordWrap(true);
      bandInfo_->setTextInteractionFlags(Qt::TextSelectableByMouse);
      pl->addWidget(bandInfo_);
      connect(edit, &QPushButton::clicked, this, [this]{ editBandPath(); });
      connect(bandSource_, &QComboBox::currentIndexChanged, this, [this]{ refreshBandPlot(); });
    }
    auto *row = new QHBoxLayout;
    view = new PlotView;
    legend = new QListWidget;
    legend->setMaximumWidth(220);
    row->addWidget(view, 1);
    row->addWidget(legend);
    pl->addLayout(row, 1);
    auto *buttons = new QHBoxLayout;
    auto *fit = new QPushButton(QString::fromUtf8("全体表示"));
    buttons->addWidget(fit);
    connect(fit, &QPushButton::clicked, view, [view] { view->fit(); });
    if (!dos) {
      auto *min = new QDoubleSpinBox;
      auto *max = new QDoubleSpinBox;
      for (auto *field : {min, max}) {
        field->setRange(-1e8, 1e8);
        field->setDecimals(4);
        field->setSuffix(" eV");
        field->setKeyboardTracking(false);
      }
      min->setValue(-5); max->setValue(5);
      buttons->addWidget(new QLabel(QStringLiteral("エネルギー")));
      buttons->addWidget(min);
      buttons->addWidget(new QLabel(QStringLiteral("～")));
      buttons->addWidget(max);
      auto *apply = new QPushButton(QStringLiteral("範囲を適用"));
      buttons->addWidget(apply);
      connect(apply, &QPushButton::clicked, this, [this,view,min,max] {
        if (!view->setEnergyRange(min->value(), max->value()))
          status_->setText(QStringLiteral("エネルギーの下限は上限より小さくしてください。"));
      });
      view->rangeChanged = [min,max](double lo, double hi) {
        min->setValue(lo); max->setValue(hi);
      };
    }
    auto *csv = new QPushButton("CSV");
    buttons->addWidget(csv);
    connect(csv, &QPushButton::clicked, this, [this, view] {
      auto name = QFileDialog::getSaveFileName(this, "CSV", {}, "CSV (*.csv)");
      if (name.isEmpty())
        return;
      try {
        std::ostringstream s;
        write_plot_csv(s, view->data());
        writeFile(name, QByteArray::fromStdString(s.str()));
      } catch (const std::exception &e) {
        showError(QString::fromUtf8(e.what()));
      }
    });
    auto *png = new QPushButton("PNG");
    buttons->addWidget(png);
    connect(png, &QPushButton::clicked, this, [this, view] {
      auto name = QFileDialog::getSaveFileName(this, "PNG", {}, "PNG (*.png)");
      if (!name.isEmpty() && !view->grab().save(name))
        showError(QString::fromUtf8("画像を保存できません。"));
    });
    buttons->addStretch();
    pl->addLayout(buttons);
    connect(legend, &QListWidget::itemChanged, this,
            [view](QListWidgetItem *item) {
              view->setCurveVisible(item->text().toStdString(), item->checkState() == Qt::Checked);
            });
    if (dos)
      pl->addWidget(
          new QLabel(QString::fromUtf8("PDOSは出力ファイルを選択して表示します"
                                       "。積分列は初期表示では非表示です。")));
    return page;
  };
  views_->addTab(bandPage_ = plotPage(bandView_, bandLegend_, false),
                 QString::fromUtf8("バンド分散"));
  views_->addTab(dosPage_ = plotPage(dosView_, dosLegend_, true), "DOS / PDOS");
  log_ = new QPlainTextEdit;
  log_->setReadOnly(true);
  log_->setFont(QFont("Consolas", 10));
  log_->setMaximumBlockCount(1500);
  log_->setLineWrapMode(QPlainTextEdit::NoWrap);
  log_->setUndoRedoEnabled(false);
  views_->addTab(log_, QString::fromUtf8("計算ログ"));
  consoleWindow_ = new QDialog(this, Qt::Window | Qt::WindowMinMaxButtonsHint | Qt::WindowCloseButtonHint);
  consoleWindow_->setWindowTitle(QStringLiteral("計算コンソール — OpenMX Desktop"));
  consoleWindow_->resize(840, 480);
  auto *consoleLayout = new QVBoxLayout(consoleWindow_);
  consoleGpu_ = new QLabel;
  consoleGpu_->hide();
  consoleLayout->addWidget(consoleGpu_);
  consoleView_ = new QPlainTextEdit;
  consoleView_->setReadOnly(true);
  consoleView_->setFont(log_->font());
  consoleView_->setLineWrapMode(QPlainTextEdit::NoWrap);
  consoleView_->setDocument(log_->document());
  consoleLayout->addWidget(consoleView_);
  auto *results = new QWidget;
  auto *rl = new QVBoxLayout(results);
  resultFiles_ = new QListWidget;
  rl->addWidget(resultFiles_);
  auto *folder = new QPushButton(QString::fromUtf8("フォルダーを選ぶ"));
  rl->addWidget(folder);
  connect(folder, &QPushButton::clicked, this, [this] {
    auto path = QFileDialog::getExistingDirectory(
        this, QString::fromUtf8("計算結果"), resultsDir_);
    if (!path.isEmpty())
      openResultsDirectory(path);
  });
  connect(resultFiles_, &QListWidget::itemDoubleClicked, this,
          [this](QListWidgetItem *i) {
            openResult(QDir(resultsDir_).filePath(i->text()));
          });
  views_->addTab(results, QString::fromUtf8("結果ファイル"));
  status_ = new QLabel;
  status_->setWordWrap(true);
  layout->addWidget(status_);
  setCentralWidget(central);
  structureView_->selected = [this](int i) {
    if (i < atoms_->rowCount())
      atoms_->selectRow(i);
  };
  structureView_->moved = [this](int i, Vec3 p) {
    if (updating_ || !geometryValid_)
      return;
    try {
      Document d(raw_->toPlainText().toStdString());
      auto s = d.structure();
      s.atoms.at(std::size_t(i)).position = p;
      d.set_structure(s);
      replaceText(d.text());
    } catch (const std::exception &e) {
      status_->setText(QString::fromUtf8(e.what()));
    }
  };
  connect(atoms_, &QTableWidget::currentCellChanged, this,
          [this](int row, int, int, int) { structureView_->setSelected(row); });
}
void MainWindow::editBandPath() {
  try {
    Document doc(raw_->toPlainText().toStdString());
    QDialog dialog(this);
    dialog.setWindowTitle(QStringLiteral("バンドのk点経路"));
    dialog.resize(800, 380);
    QVBoxLayout layout(&dialog);
    layout.addWidget(new QLabel(QStringLiteral("座標は逆格子ベクトルの分率座標です。各行が1つの区間です。")));
    QTableWidget table(0, 9);
    table.setHorizontalHeaderLabels({QStringLiteral("点数"), "kx₁","ky₁","kz₁","kx₂","ky₂","kz₂",
                                     QStringLiteral("始点名"),QStringLiteral("終点名")});
    table.horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    table.setSelectionBehavior(QAbstractItemView::SelectRows);
    layout.addWidget(&table);
    auto append = [&](const std::vector<std::string> &fields) {
      const int r = table.rowCount();
      table.insertRow(r);
      for (int c=0; c<9; ++c)
        table.setItem(r,c,item(c<int(fields.size()) ? QString::fromStdString(fields[c]) : QString()));
    };
    for (const auto &row : doc.block("Band.kpath")) {
      auto fields = tokens(row);
      if (!fields.empty()) append(fields);
    }
    auto addSegment = [&] {
      std::vector<std::string> row{"40","0","0","0","0.5","0","0","G","X"};
      if (const int last = table.rowCount()-1; last >= 0) {
        for (int axis=0; axis<3; ++axis) row[1+axis] = tableText(&table,last,4+axis).toStdString();
        row[7] = tableText(&table,last,8).toStdString();
        row[8].clear();
      }
      append(row);
    };
    if (!table.rowCount()) addSegment();
    QDialogButtonBox buttons(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    auto *suggest = buttons.addButton(QStringLiteral("格子から経路を生成"),QDialogButtonBox::ActionRole);
    auto *add = buttons.addButton(QStringLiteral("区間を追加"),QDialogButtonBox::ActionRole);
    auto *remove = buttons.addButton(QStringLiteral("選択区間を削除"),QDialogButtonBox::ActionRole);
    QLabel message;
    message.setWordWrap(true);
    layout.addWidget(&message);
    layout.addWidget(&buttons);
    connect(suggest, &QPushButton::clicked, &dialog, [&] {
      try {
        const auto path = viewer_band_path(band_reference_cell(doc, doc.structure().cell));
        if (path.segments.empty()) {
          message.setText(QStringLiteral("この格子の経路を特定できません。区間を手入力してください。"));
          return;
        }
        table.setRowCount(0);
        for (const auto &line : band_rows(path.segments)) append(tokens(line));
        message.setText(QStringLiteral("格子型 %1 の経路です。「保存」で入力に反映します。").arg(QString::fromStdString(path.lattice)));
      } catch (const std::exception &e) { message.setText(QString::fromUtf8(e.what())); }
    });
    connect(add,&QPushButton::clicked,&dialog,addSegment);
    connect(remove,&QPushButton::clicked,&dialog,[&]{ if (table.currentRow()>=0) table.removeRow(table.currentRow()); });
    connect(&buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    connect(&buttons,&QDialogButtonBox::accepted,&dialog,[&]{
      std::vector<std::string> rows;
      for (int r=0; r<table.rowCount(); ++r) {
        QStringList fields;
        for (int c=0; c<9; ++c) fields << tableText(&table,r,c);
        rows.push_back(fields.join(' ').toStdString());
      }
      try { doc.set_band_path(rows); dialog.accept(); }
      catch (const std::exception &e) { message.setText(QString::fromUtf8(e.what())); }
    });
    if (dialog.exec()==QDialog::Accepted) replaceText(doc.text());
  } catch (const std::exception &e) { showError(QString::fromUtf8(e.what())); }
}
void MainWindow::editScalar(const QString &key, const QString &value) {
  try {
    Document d(raw_->toPlainText().toStdString());
    if (key.compare("scf.XcType", Qt::CaseInsensitive) == 0)
      d.set_functional(value.toStdString());
    else {
      d.set(key.toStdString(), value.toStdString());
      if (on(value.toStdString())) {
        if (key == "DosGauss.fileout") d.set("Dos.fileout", "off");
        if (key == "Dos.fileout") d.set("DosGauss.fileout", "off");
        if (key == "Band.dispersion" || key == "FermiSurfer.fileout" || key == "DosGauss.fileout")
          d.set("scf.EigenvalueSolver", "Band");
      }
    }
    replaceText(d.text());
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::replaceText(const std::string &text, bool fit) {
  updating_ = true;
  QTextCursor cursor(raw_->document());
  cursor.beginEditBlock();
  cursor.select(QTextCursor::Document);
  cursor.insertText(QString::fromStdString(text));
  cursor.endEditBlock();
  updating_ = false;
  modified_ = true;
  updateFromText(fit);
}
void MainWindow::updateFromText(bool fit) {
  if (updating_)
    return;
  updating_ = true;
  try {
    Document d(raw_->toPlainText().toStdString());
    const auto functional =
        canonical_functional(d.value("scf.XcType", "GGA-PBE"));
    if (!lastFunctional_.empty() && functional != lastFunctional_) {
      d.set_functional(functional);
      if (d.text() != raw_->toPlainText().toStdString()) {
        QTextCursor cursor(raw_->document());
        cursor.beginEditBlock();
        cursor.select(QTextCursor::Document);
        cursor.insertText(QString::fromStdString(d.text()));
        cursor.endEditBlock();
      }
    }
    hybridSettings_->setVisible(functional == "HSE06" || functional == "PBE0");
    auto *hybridForm = static_cast<QFormLayout *>(hybridSettings_->layout());
    hybridForm->setRowVisible(fields_["scf.exx.omega"], functional == "HSE06");
    const auto structure = d.structure();
    lastFunctional_ = functional;
    inputStructure_ = structure;
    geometryValid_ = true;
    for (auto i = fields_.begin(); i != fields_.end(); ++i) {
      const auto v = QString::fromStdString(
          d.value(i.key().toStdString(), defaults_[i.key()].toStdString()));
      QSignalBlocker blocked(i.value());
      if (auto *combo = qobject_cast<QComboBox *>(i.value()))
        combo->setCurrentText(v);
      else if (auto *check = qobject_cast<QCheckBox *>(i.value()))
        check->setChecked(on(v.toStdString()));
      else
        qobject_cast<QLineEdit *>(i.value())->setText(v);
    }
    for (auto i = blocks_.begin(); i != blocks_.end(); ++i) {
      auto rows = d.block(i.key().toStdString());
      if ((i.key() == "MD.TempControl" ||
           i.key() == "MD.CellPressureControl") &&
          !rows.empty())
        rows.erase(rows.begin());
      if (i.key() == "MO.kpoint" && rows.empty() && d.value("MO.Nkpoint", "1") == "1")
        rows.emplace_back("0.0  0.0  0.0");
      QStringList text;
      for (const auto &row : rows)
        text << QString::fromStdString(row);
      QSignalBlocker blocked(i.value());
      i.value()->setPlainText(text.join('\n'));
    }
    updateInputBand(d, structure.cell);
    QStringList segments;
    for (const auto &row : d.block("Band.kpath")) {
      const auto fields = tokens(row);
      if (fields.size() == 9)
        segments << QString::fromStdString(fields[7] + " → " + fields[8] + " (" + fields[0] + ")");
    }
    pathSummary_->setText(segments.isEmpty() ? QStringLiteral("未設定") : segments.join("  /  "));
    if (d.value("Dos.Kgrid").empty())
      qobject_cast<QLineEdit *>(fields_["Dos.Kgrid"])->setPlaceholderText(
          QStringLiteral("SCFと同じ（%1）").arg(QString::fromStdString(d.value("scf.Kgrid", "1 1 1"))));
    findChild<QLineEdit *>("dosMeshCopy")->setText(qobject_cast<QLineEdit *>(fields_["Dos.Kgrid"])->text());
    populateStructure(structure);
    if (!trajectory_) {
      structureView_->setStructure(structure, true);
      if (fit)
        structureView_->resetView();
    }
    auto problems = d.problems();
    QStringList errors;
    for (const auto &e : problems)
      errors << QString::fromStdString(e);
    status_->setText(
        errors.isEmpty()
            ? QString::fromUtf8("入力構造: ") +
                  QString::number(structure.atoms.size()) +
                  QString::fromUtf8(
                      " 原子。設定の変更は入力テキストにも反映されます。")
            : errors.join("\n"));
  } catch (const std::exception &e) {
    geometryValid_ = false;
    inputBand_ = {};
    bandError_ = QString::fromUtf8(e.what());
    refreshBandPlot();
    structureView_->setStructure({}, false);
    status_->setText(bandError_);
  }
  updating_ = false;
  updateRuntimeStatus();
}
void MainWindow::populateStructure(const Structure &s) {
  QSignalBlocker a(atoms_), b(species_), c(cell_);
  species_->setRowCount(int(s.species.size()));
  for (int r = 0; r < int(s.species.size()); ++r) {
    const auto &sp = s.species[std::size_t(r)];
    const QStringList row{
        QString::fromStdString(sp.name), QString::fromStdString(sp.basis),
        QString::fromStdString(sp.potential), QString::fromStdString(sp.mass)};
    for (int j = 0; j < 4; ++j)
      species_->setItem(r, j, item(row[j]));
  }
  for (int r = 0; r < 3; ++r)
    for (int j = 0; j < 3; ++j)
      cell_->setItem(r, j,
                     item(QString::fromStdString(
                         decimal(s.cell.a[std::size_t(r)][std::size_t(j)]))));
  atoms_->setRowCount(int(s.atoms.size()));
  for (int r = 0; r < int(s.atoms.size()); ++r) {
    const auto &at = s.atoms[std::size_t(r)];
    atoms_->setItem(r, 0, item(QString::number(r + 1)));
    QStringList extra;
    for (const auto &field : at.extra)
      extra << QString::fromStdString(field);
    atoms_->item(r, 0)->setData(Qt::UserRole, extra);
    atoms_->item(r, 0)->setFlags(atoms_->item(r, 0)->flags() &
                                 ~Qt::ItemIsEditable);
    atoms_->setItem(r, 1, item(QString::fromStdString(at.species)));
    for (int j = 0; j < 3; ++j)
      atoms_->setItem(
          r, j + 2,
          item(QString::fromStdString(decimal(at.position[std::size_t(j)]))));
    for (int j = 0; j < 7; ++j)
      atoms_->setItem(
          r, j + 5,
          item(j < int(at.extra.size())
                   ? QString::fromStdString(at.extra[std::size_t(j)])
                   : "0"));
    for (int j = 0; j < 3; ++j) {
      auto *cb = item("");
      cb->setFlags((cb->flags() | Qt::ItemIsUserCheckable) &
                   ~Qt::ItemIsEditable);
      cb->setCheckState(at.fixed[std::size_t(j)] ? Qt::Checked : Qt::Unchecked);
      atoms_->setItem(r, j + 12, cb);
    }
  }
}
void MainWindow::applyStructure() {
  try {
    Document d(raw_->toPlainText().toStdString());
    auto s = d.structure();
    s.species.clear();
    for (int r = 0; r < species_->rowCount(); ++r)
      s.species.push_back({tableText(species_, r, 0).toStdString(),
                           tableText(species_, r, 1).toStdString(),
                           tableText(species_, r, 2).toStdString(),
                           tableText(species_, r, 3).toStdString()});
    for (int r = 0; r < 3; ++r)
      for (int j = 0; j < 3; ++j)
        s.cell.a[std::size_t(r)][std::size_t(j)] =
            number(tableText(cell_, r, j).toStdString());
    s.periodic = s.cell.valid();
    const bool nc =
        openmx::desktop::lower(d.value("scf.SpinPolarization", "off")) == "nc";
    s.atoms.clear();
    for (int r = 0; r < atoms_->rowCount(); ++r) {
      Atom at;
      const auto retained =
          atoms_->item(r, 0)->data(Qt::UserRole).toStringList();
      for (const auto &value : retained)
        at.extra.push_back(value.toStdString());
      at.extra.resize(std::max(at.extra.size(), std::size_t(nc ? 7 : 2)), "0");
      at.species = tableText(atoms_, r, 1).toStdString();
      at.element = element_of(at.species);
      for (int j = 0; j < 3; ++j)
        at.position[std::size_t(j)] =
            number(tableText(atoms_, r, j + 2).toStdString());
      for (int j = 0; j < (nc ? 7 : 2); ++j) {
        const auto value = tableText(atoms_, r, j + 5).toStdString();
        (void)number(value);
        at.extra[std::size_t(j)] = value;
      }
      for (int j = 0; j < 3; ++j)
        at.fixed[std::size_t(j)] =
            atoms_->item(r, j + 12)->checkState() == Qt::Checked;
      s.atoms.push_back(at);
    }
    d.set_structure(s);
    clearOrbitalView(true);
    latestFrame_.reset();
    ++trajectoryRequest_; loadingTrajectory_ = false; trajectory_.reset();
    cube_.reset();
    clearFermiView();
    structureView_->clearSurface();
    replaceText(d.text(), true);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::applyBlock(const QString &key, QPlainTextEdit *editor) {
  try {
    Document d(raw_->toPlainText().toStdString());
    auto rows = nonempty(editor->toPlainText());
    if (key == "MD.TempControl" || key == "MD.CellPressureControl")
      rows.prepend(QString::number(rows.size()));
    if (key == "Band.kpath")
      d.set("Band.Nkpath", std::to_string(rows.size()));
    if (key == "MO.kpoint")
      d.set("MO.Nkpoint", std::to_string(rows.size()));
    std::vector<std::string> data;
    for (const auto &row : rows)
      data.push_back(row.toStdString());
    d.set_block(key.toStdString(), data);
    replaceText(d.text());
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
namespace {
struct CifSelectionCancelled {};
CifBlockSelector selectCifBlock(QWidget *parent) {
  return [parent](const std::vector<std::string> &names) -> std::size_t {
    QStringList items;
    for (const auto &name : names) items << QString::fromStdString(name);
    bool ok = false;
    const auto choice = QInputDialog::getItem(parent,QStringLiteral("CIFの構造を選択"),
        QStringLiteral("原子座標を含むデータブロック"),items,0,false,&ok);
    if (!ok) throw CifSelectionCancelled{};
    return static_cast<std::size_t>(items.indexOf(choice));
  };
}
bool cifCellOptions(QWidget *parent, char centering, bool &primitive, bool &fractional) {
  QDialog dialog(parent);
  dialog.setWindowTitle(QStringLiteral("CIFからOpenMX入力を作成"));
  QFormLayout layout(&dialog);
  QComboBox cell, coordinates;
  cell.addItem(QStringLiteral("CIF記載のセル（慣用胞の場合はそのまま）"));
  if (centering && std::string_view("ABCFIRHT").find(centering) != std::string_view::npos)
    cell.addItem(QStringLiteral("原始胞"));
  cell.setEnabled(cell.count() > 1);
  coordinates.addItems({QStringLiteral("分率座標（Frac）"), QStringLiteral("直交座標（Å）")});
  coordinates.setCurrentIndex(fractional ? 0 : 1);
  layout.addRow(QStringLiteral("単位胞"), &cell);
  layout.addRow(QStringLiteral("OpenMXの原子座標"), &coordinates);
  QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  layout.addRow(&buttons);
  QObject::connect(&buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
  QObject::connect(&buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
  if (dialog.exec() != QDialog::Accepted) return false;
  primitive = cell.currentIndex() == 1;
  fractional = coordinates.currentIndex() == 0;
  return true;
}
}
bool MainWindow::newCifInput(const QString &path, const QString &saveTo, bool primitive, bool fractional) {
  try {
    std::istringstream in(readText(path, 64000000).toStdString());
    char centering = 0;
    auto crystal = read_cif(in, &centering, saveTo.isEmpty() ? selectCifBlock(this) : CifBlockSelector{});
    if (saveTo.isEmpty() && !cifCellOptions(this, centering, primitive, fractional)) return false;
    if (primitive) crystal = cif_primitive_cell(crystal, centering);
    const QFileInfo info(path);
    QString name = info.completeBaseName();
    name.replace(QRegularExpression("[^A-Za-z0-9_-]+"), "_");
    if (name.isEmpty() || name == "_") name = "crystal";
    const auto doc = make_cif_input(std::move(crystal), name.toStdString(), fractional, backend_->currentIndex() == 1);
    // Assemble and parse first, so a broken CIF does not replace the current input.
    (void)doc.structure();
    if (modified_ && saveTo.isEmpty()) {
      auto answer = QMessageBox::question(this, QStringLiteral("現在の入力"), QStringLiteral("変更した入力を保存しますか？"),
          QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
      if (answer == QMessageBox::Cancel) return false;
      if (answer == QMessageBox::Save) { saveInput(); if (modified_) return false; }
    }
    if (!saveTo.isEmpty()) {
      if (QFileInfo(path) == QFileInfo(saveTo) || saveTo.endsWith(".cif", Qt::CaseInsensitive))
        throw std::runtime_error("CIFの上書きはできません。別の.datファイルを指定してください。");
      writeFile(saveTo, QByteArray::fromStdString(doc.text()));
    }
    canResume_ = false; sessionDir_.clear(); sessionId_.clear();
    resultFiles_->clear(); resultsDir_.clear(); runStructure_ = {};
    clearBandResult();
    setPlot(dosView_,dosLegend_,{},true);
    inputPath_ = saveTo;
    suggestedPath_ = info.dir().filePath(info.completeBaseName() + ".dat");
    latestFrame_.reset(); ++trajectoryRequest_; loadingTrajectory_ = false; trajectory_.reset(); clearOrbitalView(true); clearFermiView();
    animation_.stop(); structureView_->clearSurface();
    frames_->setRange(0, 0);
    frameInfo_->setText(QStringLiteral("入力構造"));
    lastFunctional_ = "GGA-PBE";
    replaceText(doc.text(), true);
    modified_ = saveTo.isEmpty();
    setWindowTitle(info.completeBaseName() + ".dat — OpenMX Desktop");
    views_->setCurrentWidget(structurePage_);
    return true;
  } catch (const CifSelectionCancelled &) {
    return false;
  } catch (const std::exception &e) {
    if (saveTo.isEmpty()) showError(QString::fromUtf8(e.what()));
    return false;
  }
}
void MainWindow::openInput(const QString &path) {
  if (path.endsWith(".cif", Qt::CaseInsensitive)) { newCifInput(path); return; }
  try {
    const auto text = readText(path);
    Document d(text.toStdString());
    (void)d.structure();
    d.apply_mo_defaults();
    const bool cuda = backend_->currentIndex() == 1;
    if (!supported_eigen_library(cuda, openmx::desktop::lower(d.value("scf.eigen.lib"))))
      d.set("scf.eigen.lib", default_eigen_library(cuda));
    lastFunctional_ = canonical_functional(d.value("scf.XcType", "GGA-PBE"));
    updating_ = true;
    raw_->setPlainText(QString::fromStdString(d.text()));
    updating_ = false;
    canResume_ = false; sessionDir_.clear(); sessionId_.clear();
    resultFiles_->clear(); resultsDir_.clear(); runStructure_ = {};
    clearBandResult();
    setPlot(dosView_,dosLegend_,{},true);
    inputPath_ = path;
    clearOrbitalView(true);
    frames_->setRange(0,0);
    frameInfo_->setText(QStringLiteral("入力構造"));
    suggestedPath_.clear();
    latestFrame_.reset();
    ++trajectoryRequest_; loadingTrajectory_ = false; trajectory_.reset();
    cube_.reset();
    clearFermiView();
    animation_.stop();
    structureView_->clearSurface();
    updateFromText(true);
    modified_ = false;
    setWindowTitle(QFileInfo(path).fileName() + " — OpenMX Desktop");
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::saveInput(bool saveAs) {
  auto path = inputPath_;
  if (saveAs || path.isEmpty())
    path = QFileDialog::getSaveFileName(this, QString::fromUtf8("OpenMX入力"),
                                        path.isEmpty() ? suggestedPath_ : path, "OpenMX (*.dat)");
  if (path.isEmpty())
    return;
  try {
    if (QFileInfo(path).suffix().isEmpty()) path += ".dat";
    if (path.endsWith(".cif", Qt::CaseInsensitive)) throw std::runtime_error("OpenMX入力は.datファイルに保存してください。");
    Document saved(raw_->toPlainText().toStdString());
    saved.apply_mo_defaults();
    if (saved.text() != raw_->toPlainText().toStdString()) replaceText(saved.text());
    writeFile(path, QByteArray::fromStdString(saved.text()));
    inputPath_ = path;
    setWindowTitle(QFileInfo(path).fileName() + " — OpenMX Desktop");
    modified_ = false;
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::importStructure() {
  const auto path = QFileDialog::getOpenFileName(
      this, QString::fromUtf8("構造の読み込み"), {}, "Structure (*.cif *.xyz)");
  if (path.isEmpty())
    return;
  try {
    std::istringstream stream(readText(path, 64000000).toStdString());
    Document d(raw_->toPlainText().toStdString());
    Structure s;
    if (path.endsWith(".cif", Qt::CaseInsensitive)) {
      char centering = 0;
      s = read_cif(stream, &centering, selectCifBlock(this));
      bool primitive = false, fractional = true;
      if (!cifCellOptions(this, centering, primitive, fractional)) return;
      if (primitive) s = cif_primitive_cell(s, centering);
      d.set("Atoms.SpeciesAndCoordinates.Unit", fractional ? "Frac" : "Ang");
    } else {
      s = read_xyz_frame(stream).structure;
    }
    std::map<std::string, Species> available;
    try {
      for (const auto &sp : d.structure().species)
        available[species_element(sp)] = sp;
    } catch (...) {
    }
    std::set<std::string> used;
    for (auto &a : s.atoms) {
      if (available.contains(a.element)) {
        const auto &sp = available[a.element];
        a.species = sp.name;
        for (const auto &old : inputStructure_.atoms)
          if (old.species == sp.name) {
            a.extra = old.extra;
            break;
          }
        if (used.insert(sp.name).second)
          s.species.push_back(sp);
      }
    }
    initialize_species(s, d.value("scf.XcType", "GGA-PBE"));
    d.set_structure(s);
    latestFrame_.reset();
    ++trajectoryRequest_; loadingTrajectory_ = false; trajectory_.reset();
    clearBandResult();
    clearOrbitalView(true);
    clearFermiView();
    structureView_->clearSurface();
    replaceText(d.text(), true);
    status_->setText(
        QString::fromUtf8("構造を取り込みました。PAO/VPSと各原子のup/"
                          "down電子数を確認して反映してください。"));
  } catch (const CifSelectionCancelled &) {
    return;
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::exportStructure(bool cif) {
  const auto name =
      QFileDialog::getSaveFileName(this, QString::fromUtf8("構造の書き出し"),
                                   {}, cif ? "CIF (*.cif)" : "XYZ (*.xyz)");
  if (name.isEmpty())
    return;
  try {
    std::ostringstream out;
    if (cif)
      write_cif(out, structureView_->structure());
    else {
      Frame f;
      f.structure = structureView_->structure();
      write_xyz(out, f);
    }
    writeFile(name, QByteArray::fromStdString(out.str()));
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::setPlot(PlotView *view, QListWidget *legend, PlotData data,
                         bool dos) {
  QSignalBlocker blocked(legend);
  legend->clear();
  view->setData(std::move(data));
  std::set<std::string> listed;
  for (const auto &curve : view->data().curves) {
    const auto &name = curve.name;
    if (!listed.insert(name).second) continue;
    auto *entry = new QListWidgetItem(QString::fromStdString(name), legend);
    entry->setFlags(entry->flags() | Qt::ItemIsUserCheckable);
    const bool visible = !dos || (!name.starts_with("integrated") &&
                                  !name.starts_with("column"));
    entry->setCheckState(visible ? Qt::Checked : Qt::Unchecked);
    if (!visible) view->setCurveVisible(name, false);
  }
  view->fit();
}
void MainWindow::updateInputBand(const Document &doc, const Cell &cell) {
  try {
    inputBand_ = input_band_axis(doc, cell);
    bandError_.clear();
  } catch (const std::exception &e) {
    inputBand_ = {};
    bandError_ = QString::fromUtf8(e.what());
  }
  refreshBandPlot();
}
void MainWindow::refreshBandPlot() {
  const bool haveResult = !resultBand_.segments.empty();
  const bool resultSelected = haveResult && bandSource_->currentIndex() == 1;
  const bool matches = haveResult && same_band_sampling(inputBand_, resultBand_);
  const auto &axis = resultSelected ? resultBand_ : inputBand_;
  const bool preview = !resultSelected && !matches;
  PlotData display;
  display.x_label = "k点経路 (Å⁻¹)";
  display.y_label = "E - E_F (eV)";
  display.ticks = band_ticks(axis);
  if (matches && !resultSelected) {
    // Curves use the reciprocal lattice written by the solver. Keep those exact
    // tick positions even when the input and the Band headers differ by rounding.
    const auto outputTicks = band_ticks(resultBand_);
    if (display.ticks.size() == outputTicks.size())
      for (std::size_t i=0; i<display.ticks.size(); ++i) display.ticks[i].first = outputTicks[i].first;
  }
  QStringList labels;
  for (const auto &tick : display.ticks) labels << bandTickLabel(tick.second);
  QString state;
  if (!bandError_.isEmpty() && !resultSelected) state = bandError_;
  else if (bandLoading_) state = QStringLiteral("計算結果を読み込み中…");
  else if (!bandReadError_.isEmpty()) state = bandReadError_;
  else if (resultSelected && !matches && !inputBand_.segments.empty())
    state = QStringLiteral("計算結果の経路を表示中。開いている入力とは経路または格子が異なります。");
  else if (!preview) state = QStringLiteral("計算結果　") + QFileInfo(bandFile_).fileName();
  else if (axis.segments.empty()) state = QStringLiteral("入力にk点経路がありません。");
  else if (haveResult) state = QStringLiteral("入力の経路を表示中。この経路の分散を得るには再計算してください。");
  else state = QStringLiteral("入力の経路を表示中。バンド計算後に分散が表示されます。");
  bandInfo_->setText(labels.isEmpty() ? state : labels.join(QStringLiteral(" → ")) + "\n" + state);
  bandLegend_->setVisible(!preview);
  bandView_->showBandAxis(std::move(display), preview);
}
void MainWindow::clearBandResult() {
  ++bandRequest_;
  bandLoading_ = false;
  bandFile_.clear();
  availableBand_.clear();
  bandReadError_.clear();
  resultBand_ = {};
  const QSignalBlocker block(bandSource_);
  bandSource_->setCurrentIndex(0);
  bandSource_->setEnabled(false);
  setPlot(bandView_, bandLegend_, {}, false);
  refreshBandPlot();
}
void MainWindow::loadBand(const QString &path, bool explicitFile) {
  if (path == bandFile_ && (bandLoading_ || !resultBand_.segments.empty())) {
    if (explicitFile && !bandLoading_)
      bandSource_->setCurrentIndex(same_band_sampling(inputBand_,resultBand_) ? 0 : 1);
    return;
  }
  const auto request = ++bandRequest_;
  bandFile_ = path;
  bandLoading_ = true;
  bandReadError_.clear();
  resultBand_ = {};
  bandSource_->setEnabled(false);
  setPlot(bandView_, bandLegend_, {}, false);
  refreshBandPlot();
  struct Loaded { PlotData plot; BandAxis axis; QString error; };
  auto *watcher = new QFutureWatcher<std::shared_ptr<Loaded>>(this);
  connect(watcher, &QFutureWatcherBase::finished, this, [this,watcher,request,explicitFile] {
    auto read = watcher->result();
    watcher->deleteLater();
    if (request != bandRequest_) return;
    bandLoading_ = false;
    if (!read->error.isEmpty()) {
      bandReadError_ = read->error;
    } else {
      resultBand_ = std::move(read->axis);
      setPlot(bandView_, bandLegend_, std::move(read->plot), false);
      const QSignalBlocker block(bandSource_);
      const bool showFile = inputBand_.segments.empty() ||
                            (explicitFile && !same_band_sampling(inputBand_, resultBand_));
      bandSource_->setCurrentIndex(showFile ? 1 : 0);
      bandSource_->setEnabled(true);
    }
    refreshBandPlot();
  });
  watcher->setFuture(QtConcurrent::run([path] {
    auto result = std::make_shared<Loaded>();
    try {
      std::ifstream in(QFileInfo(path).filesystemFilePath());
      if (!in) throw std::runtime_error("バンド結果ファイルを開けません。");
      result->plot = read_band(in, &result->axis);
    } catch (const std::exception &e) { result->error = QString::fromUtf8(e.what()); }
    return result;
  }));
}
void MainWindow::loadTrajectory(const QString &path) {
  animation_.stop();
  const auto request = ++trajectoryRequest_;
  const auto reference = runStructure_.atoms.empty() ? inputStructure_ : runStructure_;
  loadingTrajectory_ = true;
  views_->setCurrentWidget(structurePage_);
  frameInfo_->setText(QStringLiteral("軌跡を読み込み中…"));
  struct Loaded { TrajectorySnapshot trajectory; FrameSnapshot last; QString error; };
  auto *watcher = new QFutureWatcher<Loaded>(this);
  connect(watcher, &QFutureWatcher<Loaded>::finished, this, [this,watcher,request] {
    const auto loaded = watcher->result();
    watcher->deleteLater();
    if (request != trajectoryRequest_) return;
    loadingTrajectory_ = false;
    if (!loaded.error.isEmpty()) { frameInfo_->setText(loaded.error); return; }
    trajectory_ = loaded.trajectory;
    latestFrame_ = loaded.last;
    const QSignalBlocker block(frames_);
    frames_->setRange(0,int(trajectory_->size())-1);
    frames_->setValue(frames_->maximum());
    displayFrame(*latestFrame_,frames_->maximum());
    structureView_->resetView();
  });
  watcher->setFuture(QtConcurrent::run([path,reference] {
    Loaded loaded;
    try {
      auto indexed = std::make_shared<Trajectory>(QFileInfo(path).filesystemFilePath(),reference);
      if (!indexed->size()) throw std::runtime_error("軌跡に完了したステップがありません。");
      loaded.last = std::make_shared<Frame>(indexed->frame(indexed->size()-1));
      loaded.trajectory = std::move(indexed);
    } catch (const std::exception &e) { loaded.error = QString::fromUtf8(e.what()); }
    return loaded;
  }));
}
void MainWindow::openResult(const QString &path) {
  try {
    if (path.endsWith(".md", Qt::CaseInsensitive) ||
        path.endsWith(".xyz", Qt::CaseInsensitive)) {
      loadTrajectory(path);
      return;
    }
    if (path.endsWith(".Band", Qt::CaseInsensitive)) {
      loadBand(path, true);
      views_->setCurrentWidget(bandPage_);
      return;
    }
    if (path.endsWith(".cube", Qt::CaseInsensitive) || path.endsWith(".cub", Qt::CaseInsensitive) ||
        path.endsWith(".cube.bin", Qt::CaseInsensitive)) {
      selectOrbital(path);
      return;
    }
    if (path.endsWith(".frmsf", Qt::CaseInsensitive)) {
      loadFermi(path);
      return;
    }
    std::ifstream in(std::filesystem::path(path.toStdWString()));
    setPlot(dosView_, dosLegend_, read_dos_table(in), true);
    views_->setCurrentWidget(dosPage_);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::populateOrbitals(const QStringList &files, const QString &system) {
  struct Entry {
    QString file, system;
    bool lumo, imaginary;
    int k, spin, index;
  };
  // Cluster: spin_index[_r|_i]. Bulk: k_spin_index_r|i. Include older
  // real-only Cube names without a component suffix.
  static const QRegularExpression pattern(
      R"(^(.+)\.(homo|lumo)(\d+)_(\d+)(?:_(\d+))?(?:_([ri]))?\.(?:cube|cub)(?:\.bin)?$)",
      QRegularExpression::CaseInsensitiveOption);
  std::vector<Entry> entries;
  QSet<QString> systems;
  bool twoComponents = false;
  for (const auto &file : files) {
    const auto m = pattern.match(file);
    if (!m.hasMatch() || (!system.isEmpty() && m.captured(1) != system)) continue;
    const bool bulk = m.capturedStart(5) >= 0;
    Entry e{file, m.captured(1), m.captured(2).compare("lumo", Qt::CaseInsensitive) == 0,
            m.captured(6).compare("i", Qt::CaseInsensitive) == 0, bulk ? m.captured(3).toInt() : -1,
            m.captured(bulk ? 4 : 3).toInt(), m.captured(bulk ? 5 : 4).toInt()};
    systems.insert(e.system);
    twoComponents |= (e.spin != 0);
    entries.push_back(e);
  }
  std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
    auto key = [](const Entry &e) { return std::tie(e.system, e.lumo, e.index, e.k, e.spin, e.imaginary, e.file); };
    return key(a) < key(b);
  });
  const QDir dir(resultsDir_);
  std::vector<std::string> points;
  QString spinMode, inputSystem;
  for (const auto &input : {"OpenMX-inputs/input.dat", "input.dat"}) {
    if (!QFileInfo::exists(dir.filePath(input))) continue;
    try {
      Document deck(readText(dir.filePath(input)).toStdString());
      points = deck.block("MO.kpoint");
      spinMode = QString::fromStdString(openmx::desktop::lower(deck.value("scf.SpinPolarization","off")));
      inputSystem = QString::fromStdString(deck.value("System.Name"));
    } catch (const std::exception &) { /* The Cube names are sufficient to select orbitals. */ }
    break;
  }
  const QSignalBlocker block(orbitalChoice_);
  orbitalChoice_->clear();
  for (const auto &e : entries) {
    QStringList label;
    if (systems.size() > 1) label << e.system;
    QString level = e.lumo ? "LUMO" : "HOMO";
    if (e.index) level += (e.lumo ? "+" : "-") + QString::number(e.index);
    label << level;
    if (e.k >= 0) {
      QString k = QStringLiteral("k点 %1").arg(e.k + 1);
      if (e.system == inputSystem && std::size_t(e.k) < points.size())
        k += " (" + QString::fromStdString(points[e.k]).section('#',0,0).simplified() + ")";
      label << k;
    }
    if (twoComponents || (e.system == inputSystem && (spinMode == "on" || spinMode == "nc"))) {
      const QString spin = e.spin == 0 ? QStringLiteral("↑") : QStringLiteral("↓");
      label << (e.system == inputSystem && spinMode == "nc"
                ? QStringLiteral("スピノル成分 ") + spin : QStringLiteral("スピン ") + spin);
    }
    label << (e.imaginary ? QStringLiteral("虚部") : QStringLiteral("実部"));
    orbitalChoice_->addItem(label.join(QStringLiteral("　")), dir.absoluteFilePath(e.file));
    orbitalChoice_->setItemData(orbitalChoice_->count()-1, e.file, Qt::ToolTipRole);
  }
  orbitalChoice_->setEnabled(!entries.empty());
  orbitalChoice_->setCurrentIndex(orbitalChoice_->findData(cubePath_));
}
void MainWindow::clearOrbitalView(bool clearChoices) {
  ++cubeRequest_;
  if (cubeReadCancel_) cubeReadCancel_->store(true);
  if (moPane_.task) moPane_.task->store(true);
  moPane_.task.reset();
  cubeLoading_ = false;
  cubePath_.clear();
  cube_.reset();
  const QSignalBlocker block(orbitalChoice_);
  orbitalChoice_->setCurrentIndex(-1);
  if (clearChoices) {
    orbitalChoice_->clear();
    orbitalChoice_->setEnabled(false);
  }
  moPane_.view->clearSurface();
  moPane_.view->setStructure({});
  moPane_.info->setText(QStringLiteral("描画する軌道を選択してください。"));
}
void MainWindow::selectOrbital(const QString &path) {
  if (path.isEmpty()) return;
  clearOrbitalView();
  cubePath_ = QFileInfo(path).absoluteFilePath();
  {
    const QSignalBlocker block(orbitalChoice_);
    orbitalChoice_->setCurrentIndex(orbitalChoice_->findData(cubePath_));
  }
  views_->setCurrentWidget(orbitalPage_);
  loadCube(cubePath_);
}
void MainWindow::loadCube(const QString &path, int dataset, bool chooseDataset) {
  struct Loaded { std::shared_ptr<Cube> cube; QString error; double peak = 0; };
  const auto request = ++cubeRequest_;
  cubeReadCancel_ = std::make_shared<std::atomic_bool>(false);
  const auto cancel = cubeReadCancel_;
  cubeLoading_ = true;
  moPane_.info->setText(QStringLiteral("軌道を読み込み中　") + QFileInfo(path).fileName());
  auto *watcher = new QFutureWatcher<Loaded>(this);
  connect(watcher, &QFutureWatcher<Loaded>::finished, this, [this, watcher, request, path, chooseDataset] {
    const auto loaded = watcher->result();
    watcher->deleteLater();
    if (request != cubeRequest_) return;
    cubeLoading_ = false;
    if (!loaded.error.isEmpty()) {
      moPane_.info->setText(QFileInfo(path).fileName() + "　" + loaded.error);
      return;
    }
    if (chooseDataset && loaded.cube->dataset_ids.size() > 1) {
      QStringList choices;
      for (int id : loaded.cube->dataset_ids) choices << QString::number(id);
      bool ok = false;
      const auto selection = QInputDialog::getItem(this, QStringLiteral("Cubeデータの選択"),
          QStringLiteral("軌道・データセットID"), choices, 0, false, &ok);
      if (!ok || request != cubeRequest_) return;
      const int index = choices.indexOf(selection);
      if (index > 0) { loadCube(path, index, false); return; }
    }
    cube_ = loaded.cube;
    if (loaded.peak > 0 && loaded.peak <= iso_->value())
      iso_->setValue(std::max(iso_->minimum(), loaded.peak * .2));
    moPane_.view->setStructure(cube_->structure, false);
    generateSurface(true);
  });
  watcher->setFuture(QtConcurrent::run([path, dataset, cancel] {
    Loaded result;
    try {
      std::ifstream in(QFileInfo(path).filesystemFilePath(), std::ios::binary);
      if (!in) throw std::runtime_error("Cubeファイルを開けません。");
      const bool binary = path.endsWith(".bin", Qt::CaseInsensitive);
      result.cube = std::make_shared<Cube>(binary ? read_openmx_binary_cube(in)
          : read_cube(in, std::size_t(dataset), [cancel]{ return cancel->load(); }));
      for (double value : result.cube->grid.values) result.peak = std::max(result.peak, std::abs(value));
    } catch (const std::exception &error) { result.error = QString::fromUtf8(error.what()); }
    return result;
  }));
}
void MainWindow::clearFermiView(bool clearChoices) {
  ++fermiRequest_;
  fermiLoading_ = false;
  if (fsPane_.task) fsPane_.task->store(true);
  fsPane_.task.reset();
  fermiPath_.clear();
  fermi_.reset();
  fsPane_.view->clearSurface();
  fsPane_.info->setText(QStringLiteral("フェルミ面ファイルを選択してください。"));
  if (clearChoices) {
    const QSignalBlocker blocker(fermiChoice_);
    fermiChoice_->clear();
    fermiChoice_->setEnabled(false);
  }
}
void MainWindow::loadFermi(const QString &path) {
  if (path.isEmpty()) return;
  clearFermiView(false);
  fermiPath_ = QFileInfo(path).absoluteFilePath();
  {
    const QSignalBlocker blocker(fermiChoice_);
    int index = fermiChoice_->findData(fermiPath_);
    if (index < 0) {
      fermiChoice_->addItem(QFileInfo(path).fileName(), fermiPath_);
      index = fermiChoice_->count() - 1;
    }
    fermiChoice_->setCurrentIndex(index);
    fermiChoice_->setEnabled(true);
  }
  views_->setCurrentWidget(fermiPage_);
  fsPane_.info->setText(QStringLiteral("読み込み中　") + QFileInfo(path).fileName());
  const auto request = fermiRequest_;
  fermiLoading_ = true;
  struct Loaded { std::shared_ptr<FermiData> data; int band = 1; QString error; };
  auto *watcher = new QFutureWatcher<Loaded>(this);
  connect(watcher, &QFutureWatcher<Loaded>::finished, this, [this,watcher,request] {
    const auto loaded = watcher->result();
    watcher->deleteLater();
    if (request != fermiRequest_) return;
    fermiLoading_ = false;
    if (!loaded.error.isEmpty()) { fsPane_.info->setText(loaded.error); return; }
    fermi_ = loaded.data;
    surfaceBand_->setRange(1, int(fermi_->bands.size()));
    surfaceBand_->setValue(loaded.band);
    generateSurface(false);
  });
  const double level = fermiShift_->value() / hartree_ev;
  watcher->setFuture(QtConcurrent::run([path,level] {
    Loaded result;
    try {
      std::ifstream in(QFileInfo(path).filesystemFilePath());
      result.data = std::make_shared<FermiData>(read_frmsf(in));
      for (size_t i = 0; i < result.data->bands.size(); ++i) {
        const auto &values = result.data->bands[i].values;
        if (values.empty()) continue;
        const auto [lo,hi] = std::minmax_element(values.begin(), values.end());
        if (*lo < level && level < *hi) { result.band = int(i + 1); break; }
      }
    } catch (const std::exception &e) { result.error = QString::fromUtf8(e.what()); }
    return result;
  }));
}
void MainWindow::generateSurface(bool orbital) {
  auto &pane = orbital ? moPane_ : fsPane_;
  if (orbital ? !cube_ : !fermi_) return;
  if (pane.task) pane.task->store(true);
  const auto cancelled = std::make_shared<std::atomic_bool>(false);
  pane.task = cancelled;
  const auto cube = orbital ? cube_ : nullptr;
  const auto fermi = orbital ? nullptr : fermi_;
  const auto band = surfaceBand_->value() - 1;
  const double level = iso_->value(), shift = fermiShift_->value() / hartree_ev;
  const bool bz = firstBz_->isChecked();
  pane.info->setText(QStringLiteral("等値面を計算中…"));
  struct Result { std::vector<Triangle> mesh; QString error; };
  auto *watcher = new QFutureWatcher<Result>(this);
  connect(watcher, &QFutureWatcher<Result>::finished, this, [this,watcher,orbital,cancelled] {
    auto r = watcher->future().takeResult();
    watcher->deleteLater();
    auto &target = orbital ? moPane_ : fsPane_;
    if (target.task != cancelled) return;
    target.task.reset();
    if (cancelled->load()) { target.info->setText(QStringLiteral("等値面の描画を中断しました。")); return; }
    if (!r.error.isEmpty()) { target.info->setText(r.error); return; }
    const auto count = r.mesh.size();
    target.view->setSurface(std::move(r.mesh));
    target.info->setText(QStringLiteral("%1 三角形　").arg(count) +
        (orbital ? QStringLiteral("赤は正、青は負の波動関数です。") : QStringLiteral("射影重みで着色しています。")));
  });
  watcher->setFuture(
      QtConcurrent::run([cube, fermi, band, level, shift, bz, cancelled] {
        Result r;
        try {
          auto cancel = [cancelled] { return cancelled->load(); };
          if (cube) {
            r.mesh = isosurface(cube->grid, level, 1, 2000000, cancel);
            auto minus = isosurface(cube->grid, -level, -1, 2000000, cancel);
            r.mesh.insert(r.mesh.end(), minus.begin(), minus.end());
          } else {
            r.mesh = isosurface(fermi->bands.at(std::size_t(band)), shift, 0,
                                2000000, cancel);
            if (bz && !cancel())
              r.mesh = first_brillouin_zone(r.mesh, fermi->reciprocal, 2000000,
                                            cancel);
          }
          if (cancel())
            throw std::runtime_error("Cancelled.");
        } catch (const std::exception &e) {
          r.error = QString::fromUtf8(e.what());
        }
        return r;
      }));
}
void MainWindow::showFrame(int frame) {
  if (!trajectory_ || frame < 0 || std::size_t(frame) >= trajectory_->size())
    return;
  try {
    if (latestFrame_ && size_t(frame + 1) == trajectory_->size())
      displayFrame(*latestFrame_, frame);
    else
      displayFrame(trajectory_->frame(size_t(frame)), frame);
  } catch (const std::exception &e) {
    status_->setText(QString::fromUtf8(e.what()));
  }
}
void MainWindow::displayFrame(const Frame &f, int frame) {
    structureView_->setStructure(f.structure, false);
    frameInfo_->setText(
        QString::fromUtf8("ステップ ") + QString::number(frame + 1) + " / " +
        QString::number(trajectory_->size()) +
        "   t=" + QString::number(f.time_fs, 'g', 8) +
        " fs   E=" + QString::number(f.energy_ha, 'g', 12) +
        " Ha" + (std::isfinite(f.temperature_k) ? "   T=" + QString::number(f.temperature_k, 'g', 7) + " K" : QString()) + "   " +
        (f.scf_converged ? QString::fromUtf8("SCF収束")
                         : QString::fromUtf8("SCF収束未確認")));
}

void MainWindow::scanResults(const QString &dir, const QString &system) {
  resultsDir_ = dir;
  resultFiles_->clear();
  auto files =
      QDir(dir).entryList({"*.Band", "*.md", "*.xyz", "*.frmsf", "*.cube",
                           "*.cub", "*.cube.bin", "*.DOS.*", "*.PDOS.*"},
                          QDir::Files, QDir::Name);
  const QDir root(dir);
  for (const auto &child : root.entryList({"dos", "dos-*"}, QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
    const auto tables = QDir(root.filePath(child)).entryList({"*.DOS.*", "*.PDOS.*"}, QDir::Files, QDir::Name);
    for (const auto &name : tables) files << child + "/" + name;
  }
  QFile inventory(root.filePath(".openmx-outputs.json"));
  if (inventory.open(QIODevice::ReadOnly)) {
    const auto obj = QJsonDocument::fromJson(inventory.readAll()).object();
    QSet<QString> owned;
    for (const QString &key : QStringList{"engine","dos"})
      for (const auto &name : obj.value(key).toArray()) owned.insert(name.toString());
    files.removeIf([&](const QString &name){ return !owned.contains(name); });
  }
  resultFiles_->addItems(files);
  QStringList bands;
  for (const auto &file : files)
    if (file.endsWith(".Band", Qt::CaseInsensitive)) bands << file;
  availableBand_.clear();
  const auto selectedSystem = system.isEmpty() ? QString::fromStdString(Document(raw_->toPlainText().toStdString()).value("System.Name")) : system;
  if (bands.contains(selectedSystem+".Band")) availableBand_ = root.absoluteFilePath(selectedSystem+".Band");
  else if (bands.size() == 1) availableBand_ = root.absoluteFilePath(bands.front());
  if (views_->currentWidget() == bandPage_ && bandFile_.isEmpty() && !availableBand_.isEmpty())
    loadBand(availableBand_, false);
  populateOrbitals(files, system);
  const QSignalBlocker block(fermiChoice_);
  fermiChoice_->clear();
  for (const auto &file : files)
    if (file.endsWith(".frmsf", Qt::CaseInsensitive))
      fermiChoice_->addItem(file, root.absoluteFilePath(file));
  fermiChoice_->setEnabled(fermiChoice_->count() > 0);
  fermiChoice_->setCurrentIndex(fermiChoice_->findData(fermiPath_));
}
void MainWindow::updateSolverChoices() {
  const bool cuda = backend_->currentIndex() == 1;
  auto *choice = qobject_cast<QComboBox *>(fields_.value("scf.eigen.lib"));
  const QSignalBlocker block(choice);
  const auto fallback = QString::fromLatin1(default_eigen_library(cuda));
  defaults_["scf.eigen.lib"] = fallback;
  choice->clear();
  choice->addItem(fallback);
  if (!cuda) choice->addItem("scalapack");
}
void MainWindow::updateRuntimeStatus() {
  if (!runtime_)
    return;
  const Document doc(raw_ ? raw_->toPlainText().toStdString() : std::string{});
  const auto problem = runner_.runtimeProblem(backend_->currentIndex() == 1, ranks_->value(), &doc,
                                              devices_->text().count(',') + 1);
  runtime_->setTextFormat(Qt::RichText);
  runtime_->setOpenExternalLinks(true);
  runtime_->setText(
      problem.isEmpty()
          ? (backend_->currentIndex() ? QString::fromUtf8("同梱CUDAエンジンで計算できます。")
                                      : QString::fromUtf8("同梱CPUエンジンで計算できます（MS-MPI）。"))
          : problem.startsWith(QStringLiteral("CPU専用ZIP"))
              ? problem.toHtmlEscaped() + QStringLiteral(" <a href=\"https://github.com/dc1394/openmx4.0_gpu/tree/feature/windows-qt-desktop/desktop\">配布ページ</a>")
              : problem.toHtmlEscaped());
  run_->setEnabled(problem.isEmpty() && geometryValid_ && !runner_.running() &&
                   !postProcess_);
  resume_->setEnabled(run_->isEnabled() && canResume_ && !sessionDir_.isEmpty() &&
                      QDir(sessionDir_) == QDir(outputDirectory_));
  devices_->setEnabled(backend_->currentIndex() == 1);
}
bool MainWindow::chooseOutputDirectory() {
  if (runner_.running() || postProcess_) return false;
  const auto path = QFileDialog::getExistingDirectory(this, QStringLiteral("計算結果の保存先（次回も使用）"),
      outputDirectory_.isEmpty() ? QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation) : outputDirectory_);
  if (path.isEmpty()) return false;
  outputDirectory_ = QDir(path).absolutePath();
  QSettings().setValue("calculation/outputDirectory", outputDirectory_);
  run_->setToolTip(QDir::toNativeSeparators(outputDirectory_));
  updateRuntimeStatus();
  status_->setText(QStringLiteral("計算結果の保存先　") + QDir::toNativeSeparators(outputDirectory_));
  return true;
}
void MainWindow::lockOutputDirectory(const QString &directory) {
  auto lock = std::make_unique<QLockFile>(QDir(directory).filePath(".openmx-desktop.lock"));
  lock->setStaleLockTime(0);
  if (!lock->tryLock())
    throw std::runtime_error("保存先を使用できません。他の計算が実行中か、書き込みが許可されていません。");
  outputLock_ = std::move(lock);
}
void MainWindow::rememberCalculation(const QString &directory) {
  const auto saved = readCalculation(directory);
  if (saved.id.isEmpty()) return;
  sessionDir_ = saved.directory;
  sessionId_ = saved.id;
  savedSteps_ = saved.result.value("frames").toInt();
  canResume_ = saved.restartable;
  QSettings().setValue("calculation/lastResults", sessionDir_);
  resume_->setToolTip(canResume_ ? QDir::toNativeSeparators(sessionDir_)
                                 : QStringLiteral("この計算には使用できる再開データがありません。"));
}
bool MainWindow::restoreCalculation(const QString &directory) {
  const auto saved = readCalculation(directory);
  if (saved.id.isEmpty()) return false;
  try {
    const Document source(readText(saved.source).toStdString());
    (void)source.structure();
    {
      const QSignalBlocker block(backend_);
      backend_->setCurrentIndex(saved.run.value("backend").toString()=="CUDA" ? 1 : 0);
      updateSolverChoices();
    }
    openInput(saved.source);
    outputDirectory_ = saved.directory;
    QSettings().setValue("calculation/outputDirectory", outputDirectory_);
    run_->setToolTip(QDir::toNativeSeparators(outputDirectory_));
    // Keep the saved calculation's managed snapshot immutable when editing.
    inputPath_.clear();
    suggestedPath_ = QDir(directory).filePath(saved.system + "-edited.dat");
    runStructure_ = inputStructure_;
    runWantsOrbitals_ = on(source.value("MO.fileout","off"));
    rememberCalculation(directory);
    scanResults(directory, saved.system);
    const auto trajectory = QDir(directory).filePath(saved.system+".md");
    if (QFileInfo(trajectory).size() > 0) openResult(trajectory);
    const auto paths = QDir::toNativeSeparators(sessionDir_);
    QFile log(QDir(directory).filePath("console.log"));
    if (log.open(QIODevice::ReadOnly)) {
      if (log.size()>196608) { log.seek(log.size()-196608); log.readLine(); }
      log_->setPlainText(QString::fromUtf8(log.readAll()));
      log_->moveCursor(QTextCursor::End);
    }
    const bool cuda = saved.run.value("backend").toString() == "CUDA";
    consoleGpu_->setVisible(cuda);
    waitingForCuda_ = false;
    if (cuda)
      consoleGpu_->setText(saved.result.value("cudaSolve").toBool()
          ? confirmedCudaText(saved.run.value("devices").toString("0"))
          : QStringLiteral("GPU対角化 未確認（gpusolver）"));
    ranks_->setValue(saved.run.value("ranks").toInt(1));
    threads_->setValue(saved.run.value("threads").toInt(1));
    devices_->setText(saved.run.value("devices").toString("0"));
    if (runWantsOrbitals_ && orbitalChoice_->count()) orbitalChoice_->setCurrentIndex(0);
    setWindowTitle(saved.system + QStringLiteral(" — OpenMX Desktop"));
    status_->setText(QStringLiteral("前回の計算を復元しました。%1 ステップ　%2").arg(savedSteps_).arg(paths));
    updateRuntimeStatus();
    return true;
  } catch (const std::exception &e) { status_->setText(QString::fromUtf8(e.what())); return false; }
}
void MainWindow::openResultsDirectory(const QString &directory) {
  if (runner_.running() || postProcess_) return;
  if (modified_) {
    const auto answer = QMessageBox::question(this,QStringLiteral("入力を保存"),QStringLiteral("変更した入力を保存しますか？"),
                         QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
    if (answer == QMessageBox::Cancel) return;
    if (answer == QMessageBox::Save) { saveInput(); if (modified_) return; }
  }
  if (!restoreCalculation(directory)) {
    canResume_ = false;
    sessionDir_.clear();
    sessionId_.clear();
    updateRuntimeStatus();
    clearOrbitalView(true);
    clearFermiView();
    clearBandResult();
    scanResults(directory);
  }
}
void MainWindow::run(bool resume) {
  try {
    Document d(raw_->toPlainText().toStdString());
    if (resume) {
      if (!canResume_ || QDir(outputDirectory_) != QDir(sessionDir_)) return;
      if (openmx::desktop::lower(d.value("MD.Type","nomd")) != "nomd" &&
          QString::fromStdString(d.value("MD.maxIter","1")).toInt() <= savedSteps_) {
        bool ok = false;
        const int count = QInputDialog::getInt(this, QStringLiteral("計算の継続"),
            QStringLiteral("%1 ステップ保存されています。追加するステップ数").arg(savedSteps_),
            1, 1, std::numeric_limits<int>::max()-savedSteps_, 1, &ok);
        if (!ok) return;
        d.set("MD.maxIter",std::to_string(savedSteps_ + count));
        replaceText(d.text());
      }
    }
    const auto problems = d.problems();
    if (!problems.empty()) {
      QStringList p;
      for (const auto &s : problems)
        p << QString::fromStdString(s);
      showError(p.join('\n'));
      return;
    }
    if ((outputDirectory_.isEmpty() || !QDir(outputDirectory_).exists()) && !chooseOutputDirectory()) return;
    RunOptions options;
    options.cuda = backend_->currentIndex() == 1;
    options.ranks = ranks_->value();
    options.threads = threads_->value();
    options.devices = devices_->text();
    options.outputRoot = outputDirectory_;
    if (resume) { options.resumeFrom = sessionDir_; options.sessionId = sessionId_; }
    startCalculation(d, options);
  } catch (const std::exception &e) {
    showError(QString::fromUtf8(e.what()));
  }
}
void MainWindow::startCalculation(const Document &original, const RunOptions &options) {
  Document d = original;
  d.apply_mo_defaults();
  runStructure_ = d.structure();
  lockOutputDirectory(options.outputRoot);
  runWantsOrbitals_ = on(d.value("MO.fileout"));
  clearBandResult();
  clearOrbitalView(true);
  animation_.stop();
  latestFrame_.reset();
  ++trajectoryRequest_; loadingTrajectory_ = false; trajectory_.reset();
  cube_.reset();
  clearFermiView();
  structureView_->clearSurface();
  structureView_->setStructure(runStructure_, false);
  frames_->setRange(0, 0);
  frameInfo_->clear();
  if (options.resumeFrom.isEmpty()) log_->clear();
  try { runner_.start(d, options); }
  catch (...) { outputLock_.reset(); throw; }
  waitingForCuda_ = options.cuda;
  consoleGpu_->setVisible(options.cuda);
  if (options.cuda)
    consoleGpu_->setText(QStringLiteral("GPU対角化 確認待ち（gpusolver、GPU ID %1）").arg(options.devices));
  stop_->setEnabled(true);
  showConsole();
  updateRuntimeStatus();
  status_->setText(QStringLiteral("計算中"));
}
bool MainWindow::verifyCalculation(const QString &input, const QString &outputRoot, int ranks, const QString &devices) {
  if (outputRoot != "--saved") {
    outputDirectory_ = QDir(outputRoot).absolutePath();
    QSettings().setValue("calculation/outputDirectory", outputDirectory_);
  }
  if (outputDirectory_.isEmpty() || !QDir(outputDirectory_).exists()) return false;
  const bool resume = input == "--resume";
  if (resume) {
    QElapsedTimer indexTime;
    indexTime.start();
    while (loadingTrajectory_ && indexTime.elapsed()<30000)
      QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents, 50);
    if (!canResume_ || !trajectory_ || !trajectory_->size() || int(trajectory_->size()) != savedSteps_ ||
        frames_->value() != savedSteps_-1 || resultFiles_->count()==0 || log_->toPlainText().isEmpty() ||
        ranks_->value()!=ranks || threads_->value()!=2 ||
        backend_->currentIndex() != (devices.isEmpty()?0:1)) return false;
    if (qEnvironmentVariableIsSet("OPENMX_VERIFY_ENABLE_MO")) {
      auto *mo = qobject_cast<QCheckBox *>(fields_["MO.fileout"]);
      if (mo->isChecked()) return false;
      mo->click();
    }
    const auto scfMax = qEnvironmentVariable("OPENMX_VERIFY_SCF_ITERATIONS");
    if (!scfMax.isEmpty()) editScalar("scf.maxIter",scfMax);
    const auto target = qEnvironmentVariable("OPENMX_VERIFY_TARGET_STEP");
    if (!target.isEmpty()) editScalar("MD.maxIter",target);
  } else openInput(input);
  if (!geometryValid_ || runner_.running() || ranks < 1) return false;
  backend_->setCurrentIndex(devices.isEmpty()?0:1);
  if (!devices.isEmpty()) devices_->setText(devices);
  ranks_->setValue(ranks);
  threads_->setValue(2);
  updateRuntimeStatus();
  auto *startButton = resume ? resume_ : run_;
  if (!startButton->isEnabled()) return false;
  QEventLoop wait;
  QTimer timeout;
  timeout.setSingleShot(true);
  bool success = false;
  QElapsedTimer elapsed;
  elapsed.start();
  qint64 lastTick = 0, longestGap = 0;
  int ticks = 0, hiddenRevision = 0;
  const bool testConsole = qEnvironmentVariableIsSet("OPENMX_VERIFY_REOPEN_CONSOLE");
  bool closedDuringRun = false, reopenedDuringRun = false;
  QTimer heartbeat;
  heartbeat.setInterval(40);
  connect(&heartbeat, &QTimer::timeout, &wait, [&] {
    const auto now = elapsed.elapsed();
    longestGap = std::max(longestGap, now - lastTick);
    lastTick = now;
    ++ticks;
    if (closedDuringRun && !reopenedDuringRun && runner_.running() &&
        log_->document()->revision() != hiddenRevision && log_->document()->characterCount() > 512) {
      consoleAction_->trigger();
      reopenedDuringRun = consoleWindow_->isVisible() && consoleView_->document() == log_->document();
    }
  });
  heartbeat.start();
  show();
  auto previous = runner_.finished;
  bool engineDone = false, switched = false, testingFermi = false;
  QString automatic, alternate;
  int autoTriangles = 0, alternateTriangles = 0, fermiTriangles = 0;
  QJsonArray choices;
  runner_.finished = [&](int code, bool stopped, bool complete) {
    previous(code, stopped, complete);
    engineDone = true;
    if (complete && !stopped && trajectory_ && trajectory_->size() &&
        frames_->value() == int(trajectory_->size()) - 1) {
      const auto last = trajectory_->frame(trajectory_->size() - 1);
      const auto &shown = structureView_->structure();
      success = last.scf_converged && std::isfinite(last.energy_ha) &&
                shown.atoms.size() == last.structure.atoms.size() && !shown.atoms.empty();
      for (std::size_t i = 0; success && i < shown.atoms.size(); ++i)
        success = norm(shown.atoms[i].position - last.structure.atoms[i].position) < 1e-9;
    }
    for (int i = 0; i < orbitalChoice_->count(); ++i) choices.append(orbitalChoice_->itemText(i));
  };
  QJsonArray previewTicks;
  for (const auto &tick : bandView_->data().ticks) previewTicks.append(bandTickLabel(tick.second));
  QTimer settled;
  settled.setInterval(50);
  connect(&settled, &QTimer::timeout, &wait, [&] {
    if (!engineDone || postProcess_ || cubeLoading_ || moPane_.task || fermiLoading_ || fsPane_.task) return;
    if (success && runWantsOrbitals_ && !choices.isEmpty()) {
      if (!switched) {
        automatic = QFileInfo(cubePath_).fileName();
        autoTriangles = int(moPane_.view->surfaceTriangleCount());
        success = cube_ && views_->currentWidget() == orbitalPage_ && orbitalChoice_->currentIndex() == 0 &&
                  orbitalChoice_->currentData().toString() == cubePath_;
        const auto next = orbitalChoice_->findText("LUMO+1", Qt::MatchStartsWith);
        if (success && next >= 0) {
          switched = true;
          orbitalChoice_->setCurrentIndex(next);
          return;
        }
      } else {
        alternate = QFileInfo(cubePath_).fileName();
        alternateTriangles = int(moPane_.view->surfaceTriangleCount());
        success = cube_ && orbitalChoice_->currentText().startsWith("LUMO+1");
      }
    }
    if (success && fermiChoice_->count()) {
      if (!testingFermi) {
        testingFermi = true;
        views_->setCurrentWidget(fermiPage_);
        return;
      }
      fermiTriangles = int(fsPane_.view->surfaceTriangleCount());
      success = fermi_ && fermiTriangles > 0 && views_->currentWidget()==fermiPage_ &&
                (!autoTriangles || moPane_.view->surfaceTriangleCount() > 0) && trajectory_;
    }
    if (success && trajectory_ && trajectory_->size() > 1) {
      frames_->setValue(0);
      success = frames_->value() == 0 && frameInfo_->text().contains("1 / ") && (!autoTriangles || moPane_.view->surfaceTriangleCount() > 0);
      frames_->setValue(frames_->maximum());
    }
    wait.quit();
  });
  settled.start();
  connect(&timeout, &QTimer::timeout, &wait, [&] { runner_.stop(); wait.quit(); });
  try {
    // Exercise the same start button and persisted output path as an interactive run.
    startButton->click();
    if (!runner_.running()) { runner_.finished = previous; return false; }
    if (testConsole && consoleWindow_->isVisible()) {
      hiddenRevision = log_->document()->revision();
      consoleWindow_->close();
      closedDuringRun = !consoleWindow_->isVisible() && runner_.running();
    }
    timeout.start(480000);
    wait.exec();
  } catch (const std::exception &e) {
    appendLog(QString::fromUtf8(e.what()));
  }
  QJsonArray plottedTicks;
  QString bandStatus = bandInfo_->text();
  int plottedCurves = 0;
  if (success && on(Document(raw_->toPlainText().toStdString()).value("Band.dispersion"))) {
    views_->setCurrentWidget(bandPage_);
    QElapsedTimer readTime;
    readTime.start();
    while (bandLoading_ && readTime.elapsed()<30000)
      QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents, 50);
    const auto &plot = bandView_->data();
    bandStatus = bandInfo_->text();
    plottedCurves = int(plot.curves.size());
    for (const auto &tick : plot.ticks) plottedTicks.append(bandTickLabel(tick.second));
    success = !bandLoading_ && plottedCurves > 0 && bandSource_->currentIndex() == 0 &&
              plottedTicks == previewTicks && same_band_sampling(inputBand_,resultBand_) &&
              plot.curves.size() == std::size_t(bandLegend_->count()) * resultBand_.segments.size();
    if (success) {
      // Exercise live input editing against actual eigenvalues. Relabeling keeps
      // them; resampling switches to the new preview and the file remains available.
      Document edited(raw_->toPlainText().toStdString());
      auto path = parse_band_segments(edited.block("Band.kpath"));
      path.front().left = "Kstart";
      edited.set_band_path(band_rows(path));
      replaceText(edited.text());
      success = int(bandView_->data().curves.size()) == plottedCurves &&
                bandView_->data().ticks.front().second == "Kstart";
      path.front().count++;
      edited.set_band_path(band_rows(path));
      replaceText(edited.text());
      success = success && bandView_->data().curves.empty() && !bandView_->data().ticks.empty();
      bandSource_->setCurrentIndex(1);
      success = success && int(bandView_->data().curves.size())==plottedCurves &&
                bandView_->data().ticks.front().second==resultBand_.segments.front().left;
    }
  }
  runner_.finished = previous;
  longestGap = std::max(longestGap, elapsed.elapsed() - lastTick);
  if (!runner_.directory().isEmpty()) {
    QJsonObject report{{"consoleReopenedDuringRun",reopenedDuringRun}, {"elapsedMs", elapsed.elapsed()}, {"timerEvents", ticks}, {"maxEventGapMs", longestGap},
                             {"restored", resume}, {"previewTicks",previewTicks}, {"plottedTicks",plottedTicks}, {"bandCurves",plottedCurves}, {"bandFile",QFileInfo(bandFile_).fileName()}, {"bandStatus",bandStatus}, {"fermiTriangles",fermiTriangles}, {"autoOrbital", automatic}, {"autoTriangles", autoTriangles}, {"choices", choices},
                             {"switchedOrbital", alternate}, {"switchedTriangles", alternateTriangles}};
    if (qEnvironmentVariableIsSet("OPENMX_VERIFY_CONSOLE_TEXT")) {
      report.insert("consoleText", consoleView_->toPlainText());
      report.insert("consoleGpu", consoleGpu_->isHidden() ? QString() : consoleGpu_->text());
    }
    writeFile(runner_.directory()+"/ui-timing.json",QJsonDocument(report).toJson());
  }
  return success;
}
void MainWindow::generateDos(const QString &supplied) {
  if (runner_.running() || postProcess_) {
    showError(QString::fromUtf8("計算またはDOS後処理が実行中です。"));
    return;
  }
  QString metadata = supplied;
  if (metadata.isEmpty())
    metadata = QFileDialog::getOpenFileName(
        this, QString::fromUtf8("OpenMXのDOSデータ"), resultsDir_,
        "OpenMX DOS (*.Dos.val)");
  if (metadata.isEmpty())
    return;
  try {
    const QString vector =
        metadata.left(metadata.size() - QString(".val").size()) + ".vec";
    if (!QFileInfo::exists(vector))
      throw std::runtime_error("The matching .Dos.vec file is missing.");
    QFile header(metadata);
    if (!header.open(QIODevice::ReadOnly))
      throw std::runtime_error("Cannot open DOS metadata.");
    const Document data(QString::fromUtf8(header.read(262144)).toStdString());
    const auto mode = number(data.value("mode", "1"));
    const auto atom_count = number(data.value("atomnum", "0"));
    if (atom_count < 1 || atom_count > 1000000 ||
        atom_count != std::floor(atom_count))
      throw std::runtime_error("Invalid atom count in DOS metadata.");
    const int atoms = int(atom_count);
    const auto mesh = tokens(data.value("Kgrid", "1 1 1"));
    if (mesh.size() != 3)
      throw std::runtime_error("Invalid DOS k mesh.");
    bool gamma = true;
    for (const auto &n : mesh)
      gamma = gamma && number(n) == 1;
    QString prefix;
    if (mode != 5 && mode != 6 && mode != 7 && !gamma)
      prefix = "2\n";
    if (mode != 6 && mode != 7)
      prefix += QString::number(dosWidth_->value(), 'g', 12) + "\n";
    auto scripts = std::make_shared<QStringList>();
    scripts->append(prefix + "1\n");
    std::set<int> selected;
    const auto chosen = tokens(pdosAtoms_->text().toStdString());
    if (chosen.empty())
      for (int i = 1; i <= atoms; ++i)
        selected.insert(i);
    else
      for (const auto &text : chosen) {
        double n = number(text);
        if (n < 1 || n > atoms || n != std::floor(n))
          throw std::runtime_error(
              "PDOS atom number is outside the structure.");
        selected.insert(int(n));
      }
    if (atoms == 1)
      scripts->append(prefix + "2\n");
    else {
      QString batch;
      for (int atom : selected) {
        const auto word = QString::number(atom) + " ";
        if (batch.size() + word.size() > 900) {
          scripts->append(prefix + "2\n" + batch + "\n");
          batch.clear();
        }
        batch += word;
      }
      if (!batch.isEmpty())
        scripts->append(prefix + "2\n" + batch + "\n");
    }
    const auto target = QFileInfo(metadata).absolutePath();
    if (!outputLock_) lockOutputDirectory(target);
    const bool showDos = supplied.isEmpty() || !runWantsOrbitals_ || orbitalChoice_->count() == 0;
    auto work = std::make_shared<QTemporaryDir>(QDir(target).filePath(".openmx-dos-XXXXXX"));
    if (!work->isValid()) throw std::runtime_error("DOS用の一時フォルダーを作成できません。");
    const auto directory = work->path();
    const auto name = QFileInfo(metadata).fileName();
    const bool ascii = name.toLatin1() == name.toUtf8();
    const QStringList inputArgs = ascii
        ? QStringList{QDir(directory).relativeFilePath(metadata), QDir(directory).relativeFilePath(vector)}
        : QStringList{"results.Dos.val", "results.Dos.vec"};
    const auto executable =
        QCoreApplication::applicationDirPath() + "/runtime/tools/OpenMXDos.exe";
    if (!QFileInfo::exists(executable))
      throw std::runtime_error("The bundled OpenMXDos.exe is missing.");
    writeFile(directory + "/postprocess.txt",
              ("source=" + metadata + "\nGaussian_width_eV=" +
               QString::number(dosWidth_->value(), 'g', 12) +
               "\nPDOS_atoms=" + pdosAtoms_->text() + "\n")
                  .toUtf8());
    auto *process = new QProcess(this);
    postProcess_ = process;
    process->setProgram(executable);
    process->setArguments(inputArgs);
    process->setWorkingDirectory(directory);
    process->setProcessChannelMode(QProcess::MergedChannels);
    auto index = std::make_shared<int>(0);
    connect(process, &QProcess::started, this, [process, scripts, index] {
      process->write(scripts->at(*index).toUtf8());
      process->closeWriteChannel();
    });
    connect(process, &QProcess::readyReadStandardOutput, this, [this, process] {
      appendLog(QString::fromUtf8(process->readAllStandardOutput()));
    });
    connect(process, &QProcess::errorOccurred, this,
            [this, process](QProcess::ProcessError error) {
              if (error == QProcess::FailedToStart) {
                showError(process->errorString());
                postProcess_.clear();
                outputLock_.reset();
                stop_->setEnabled(false);
                process->deleteLater();
                updateRuntimeStatus();
              }
            });
    connect(process, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
            this,
            [this, process, scripts, index,
             directory, target, work, showDos](int code, QProcess::ExitStatus status) {
              if (code == 0 && status == QProcess::NormalExit &&
                  ++*index < scripts->size()) {
                process->start();
                return;
              }
              postProcess_.clear();
              stop_->setEnabled(false);
              process->deleteLater();
              const auto files = QDir(directory).entryList({"*.DOS.*"}, QDir::Files);
              if (code == 0 && status == QProcess::NormalExit && !files.isEmpty()) {
                try {
                  publishResultFiles(directory, target, true);
                  scanResults(target);
                  if (showDos) openResult(QDir(target + "/dos").filePath(files.first()));
                  status_->setText(QStringLiteral("DOS・原子／軌道別PDOSを保存しました。 ") + target + "/dos");
                } catch (const std::exception &e) {
                  work->setAutoRemove(false);
                  status_->setText(QString::fromUtf8(e.what()) + " " + directory);
                }
              } else {
                status_->setText(QStringLiteral("DOS後処理を終了しました。計算ログを確認してください。"));
              }
              outputLock_.reset();
              updateRuntimeStatus();
            });
    stop_->setEnabled(true);
    run_->setEnabled(false);
    if (showDos) views_->setCurrentWidget(log_);
    if (ascii) {
      process->start();
    } else {
      // The legacy DOS reader uses narrow CRT paths. Copy files with Unicode
      // basenames off the UI thread; normal engine jobs use relative ASCII names.
      auto *stage = new QFutureWatcher<bool>(this);
      connect(stage, &QFutureWatcher<bool>::finished, this, [this,stage,process] {
        const bool ready = stage->result();
        stage->deleteLater();
        if (ready && postProcess_ == process) process->start();
        else {
          postProcess_.clear(); outputLock_.reset(); process->deleteLater(); stop_->setEnabled(false);
          updateRuntimeStatus();
          status_->setText(QStringLiteral("DOSファイルの準備を終了しました。"));
        }
      });
      stage->setFuture(QtConcurrent::run([metadata,vector,directory] {
        return QFile::copy(metadata,directory+"/results.Dos.val") &&
               QFile::copy(vector,directory+"/results.Dos.vec");
      }));
    }
  } catch (const std::exception &error) {
    outputLock_.reset();
    showError(QString::fromUtf8(error.what()));
  }
}

void MainWindow::closeEvent(QCloseEvent *e) {
  if (runner_.running() ||
      (postProcess_ && postProcess_->state() != QProcess::NotRunning)) {
    const auto answer = QMessageBox::question(
        this, QString::fromUtf8("計算を停止"),
        QString::fromUtf8("計算を停止して終了しますか？"));
    if (answer != QMessageBox::Yes) {
      e->ignore();
      return;
    }
    runner_.stop();
    if (postProcess_) {
      if (postProcess_->state() == QProcess::NotRunning) postProcess_.clear();
      else postProcess_->kill();
    }
  }
  if (modified_) {
    const auto answer = QMessageBox::question(
        this, QString::fromUtf8("入力を保存"),
        QString::fromUtf8("変更した入力を保存しますか？"),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel);
    if (answer == QMessageBox::Cancel) {
      e->ignore();
      return;
    }
    if (answer == QMessageBox::Save) {
      saveInput();
      if (modified_) {
        e->ignore();
        return;
      }
    }
  }
  e->accept();
}
bool MainWindow::smokeTest() {
  try {
    const auto path =
        QCoreApplication::applicationDirPath() + "/examples/Methane.dat";
    if (!QFileInfo::exists(path))
      return false;
    openInput(path);
    if (!geometryValid_ || inputStructure_.atoms.size() != 5 ||
        qobject_cast<QCheckBox *>(fields_["MO.fileout"])->isChecked() ||
        !orbitalPage_->isAncestorOf(orbitalChoice_) || !fermiPage_->isAncestorOf(fermiChoice_) ||
        structurePage_->isAncestorOf(iso_) || structurePage_->isAncestorOf(surfaceBand_))
      return false;
    for (const auto &species : inputStructure_.species) {
      const auto *standard = standard_basis(species.potential);
      if (!standard || species.basis != standard->basis)
        return false;
    }
    QTemporaryDir inputs;
    const auto cif = inputs.filePath("Al.cif"), dat = inputs.filePath("Al.dat");
    writeFile(cif, "data_Al\n_space_group_name_H-M_alt 'F m -3 m'\n"
        "_cell_length_a 4.05\n_cell_length_b 4.05\n_cell_length_c 4.05\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\nloop_\n"
        "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nAl 0 0 0\n");
    auto selected = [&](const char *value) {
      return scalarText(fields_["scf.eigen.lib"]) == QLatin1String(value) &&
             Document(raw_->toPlainText().toStdString()).value("scf.eigen.lib") == value;
    };
    editScalar("scf.eigen.lib", "scalapack");
    if (!newCifInput(cif,dat) || !selected("elpa2")) return false;
    backend_->setCurrentIndex(1);
    if (!selected("gpusolver") || !newCifInput(cif,dat) || !selected("gpusolver") ||
        Document(readText(dat).toStdString()).value("scf.eigen.lib") != "gpusolver") return false;
    backend_->setCurrentIndex(0);
    if (!selected("elpa2")) return false;

    show();
    QCoreApplication::processEvents();
    consoleAction_->trigger();
    if (!consoleWindow_->isVisible()) return false;
    consoleWindow_->close();
    appendLog(QStringLiteral("非表示中のログ\n"));
    consoleAction_->trigger();
    if (!consoleWindow_->isVisible() || !consoleView_->toPlainText().contains(QStringLiteral("非表示中のログ"))) return false;
    consoleWindow_->close();
    consoleAction_->trigger();
    if (!consoleWindow_->isVisible()) return false;
    consoleWindow_->showMinimized();
    consoleAction_->trigger();
    if (consoleWindow_->isMinimized()) return false;
    consoleWindow_->close();
    openInput(path);
    // Exercise the same path used by the functional selector. Check both
    // representations so a stale species table cannot hide a correct buffer.
    for (const auto &xc :
         {"LDA", "LSDA-CA", "LSDA-PW", "GGA-PBE", "PBE0", "HSE06", "GGA-PBE"}) {
      editScalar("scf.XcType", xc);
      const bool hybrid = QString::fromLatin1(xc) == "HSE06" || QString::fromLatin1(xc) == "PBE0";
      if (hybridSettings_->isHidden() == hybrid) return false;
      const auto state =
          Document(raw_->toPlainText().toStdString()).structure();
      for (std::size_t i = 0; i < state.species.size(); ++i) {
        const auto expected =
            potential_for_functional(state.species[i].potential, xc);
        if (!expected || *expected != state.species[i].potential ||
            tableText(species_, int(i), 2).toStdString() != *expected)
          return false;
      }
    }
    // Raw-editor changes use the same family conversion after parsing.
    Document changed(raw_->toPlainText().toStdString());
    changed.set("scf.XcType", "LSDA-CA");
    raw_->setPlainText(QString::fromStdString(changed.text()));
    parseDelay_.stop();
    updateFromText();
    if (Document(raw_->toPlainText().toStdString())
            .structure()
            .species[0]
            .potential != "H_CA19")
      return false;
    editScalar("scf.XcType", "GGA-PBE");
    resize(1450, 900);
    show();
    QCoreApplication::processEvents();
    const auto screenshot =
        QCoreApplication::applicationDirPath() + "/desktop-smoke.png";
    return grab().save(screenshot);
  } catch (...) {
    return false;
  }
}
