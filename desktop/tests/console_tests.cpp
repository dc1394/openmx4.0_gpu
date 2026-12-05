// SPDX-License-Identifier: GPL-3.0-or-later
#include "runner.hpp"
#include <QApplication>
#include <QPlainTextEdit>
#include <cstdio>
#include <stdexcept>

namespace {
void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
}

// Replay engine reports through the same line assembly, recognition, preview
// and console.log writer as a calculation. No CUDA library is substituted.
struct RunnerConsoleTest {
  static void replay(const QString &devices, const QByteArray &record) {
    QTemporaryDir directory;
    Runner runner;
    runner.resetCudaOutput(true, devices);
    runner.log_.setFileName(directory.filePath("console.log"));
    check(runner.log_.open(QIODevice::WriteOnly), "open transcript");
    QPlainTextEdit console;
    QString badge;
    int confirmations = 0;
    runner.output = [&](const QString &text){ console.insertPlainText(text); };
    runner.cudaConfirmed = [&](const QString &text){ badge = text; ++confirmations; };
    QByteArray root0, root1;
    runner.appendOutputLines(root0, "Windows CUDA eigensolver selected: gpusolver\n", false);
    runner.appendOutputLines(root1, "OPENMX_CUDA_SOLVE devices=32 solver=cuSOLVERDn FP64\n", false);
    runner.appendOutputLines(root1, "quoted " + record + "\n", false);
    const auto middle = record.size() / 2;
    runner.appendOutputLines(root1, record.first(middle), false);
    check(!runner.deviceSolve_ && badge.isEmpty(), "selection or partial line reported as active");
    runner.appendOutputLines(root1, record.sliced(middle) + "\r\n", false);
    runner.appendOutputLines(root0, record + "\n", false);
    for (int i=0; i<200; ++i) runner.appendOutputLines(root0, QByteArray(100,'x') + '\n', false);
    runner.flushPreview();
    QFile saved(runner.log_.fileName());
    check(saved.open(QIODevice::ReadOnly), "read transcript");
    const QString log = QString::fromUtf8(saved.readAll());
    const QString expected = confirmedCudaText(devices);
    check(runner.deviceSolve_ && badge == expected && confirmations == 1, "confirmed status");
    check(console.toPlainText().count(expected) == 1 && log.count(expected) == 1, "missing or duplicate status");
    check(log.contains(expected + " | " + QString::fromLatin1(record)), "wrong solver record");
    runner.resetCudaOutput(true, devices);
    runner.appendOutputLines(root0, "OpenMX native CUDA: requested devices unavailable\n", true);
    check(!runner.deviceSolve_ && runner.cudaError_.contains("unavailable") && confirmations == 1, "failed solve");
    runner.resetCudaOutput(false, {});
    runner.appendOutputLines(root0, record + "\n", true);
    check(!runner.deviceSolve_ && confirmations == 1, "CPU reported CUDA");
  }
};
int main(int argc, char **argv) {
  QApplication app(argc, argv);
  try {
    RunnerConsoleTest::replay("2", "OPENMX_CUDA_SOLVE devices=1 solver=cuSOLVERDn FP64");
    RunnerConsoleTest::replay("2,0", "OPENMX_CUDA_SOLVE devices=2 solver=cuSOLVERMg FP64");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
