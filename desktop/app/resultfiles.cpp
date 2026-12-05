// SPDX-License-Identifier: GPL-3.0-or-later
#include "resultfiles.hpp"
#include <openmx/desktop/document.hpp>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QSaveFile>
#include <QSet>
#include <QTemporaryDir>
#include <algorithm>
#include <stdexcept>

namespace {
void error(const QString &message, const QString &path) {
  throw std::runtime_error((message + " " + QDir::toNativeSeparators(path)).toStdString());
}
QJsonObject readObject(const QString &file) {
  QFile input(file);
  if (!input.open(QIODevice::ReadOnly)) error(QStringLiteral("読み込みに失敗しました。"), file);
  return QJsonDocument::fromJson(input.readAll()).object();
}
void checkPath(const QDir &root, const QString &relative) {
  const auto pieces = relative.split('/');
  if (relative.isEmpty() || relative.contains('\\') || relative.contains(':') ||
      pieces.contains("") || pieces.contains(".") || pieces.contains("..") ||
      pieces.first().startsWith(".openmx-", Qt::CaseInsensitive))
    error(QStringLiteral("計算結果の相対パスが不正です。"), relative);
  QString path = root.absolutePath();
  for (const auto &piece : pieces) {
    path += "/" + piece;
    const QFileInfo info(path);
    if (info.isSymLink() || info.isJunction())
      error(QStringLiteral("出力先にリンクが含まれています。"), path);
  }
}
QStringList filesBelow(const QString &path) {
  QStringList files;
  const QDir root(path);
  QDirIterator it(path, QDir::Files | QDir::NoSymLinks | QDir::Hidden, QDirIterator::Subdirectories);
  while (it.hasNext()) files << root.relativeFilePath(it.next());
  files.sort();
  return files;
}
// Before inventories, each Desktop run had its own directory. Recognize its
// receipt and only claim known solver outputs, never the user's input files.
QJsonObject oldDesktopInventory(const QDir &root) {
  const auto file = root.filePath("run.json");
  if (!QFileInfo::exists(file)) return {};
  const auto receipt = readObject(file);
  const auto name = receipt.value("system").toString();
  if (name.isEmpty() || !receipt.contains("runtime") || !receipt.contains("inputSha256")) return {};
  QStringList engine{"run.json", "result.json", "console.log"};
  for (const QString &ext : QStringList{"out","md","ene","npt.ene","Band","Dos.val","Dos.vec","xyz"})
    engine << name + "." + ext;
  engine += root.entryList({name+".*.cube", name+".*.cub", name+"*.frmsf", name+".*.cube.bin"}, QDir::Files);
  // Older GUI builds put all engine outputs directly in a per-run folder.
  // Keep root input.dat/source.dat intact and recognize their native checkpoint separately.
  const auto snapshot = root.filePath("input.dat#");
  QFile checkpoint(snapshot);
  if (checkpoint.open(QIODevice::ReadOnly) && checkpoint.size() <= 16000000) {
    const openmx::desktop::Document deck(checkpoint.readAll().toStdString());
    if (QString::fromStdString(deck.value("System.Name")) == name) engine << "input.dat#";
  }
  for (const QString &ext : {"crd","SD","EF","BFGS","RF","DIIS","xyz","xyz2","bulk.xyz","scfout","tden.cube","sden.cube",
                             "v0.cube","v1.cube","vHart.cube","dden.cube","EvsLC","frac","xyz_ang","xyz_au"})
    engine << name + "." + ext;
  const QString rst = name + "_rst";
  const QDir saved(root.filePath(rst));
  const auto parts = saved.entryList({name+".rst*", name+".crst*", name+".adrst*", name+".cc"},
                                      QDir::Files | QDir::NoSymLinks);
  for (const auto &part : parts) engine << rst + "/" + part;
  return {{"engine", QJsonArray::fromStringList(engine)}};
}
void moveFile(const QString &from, const QString &to) {
  if (!QDir().mkpath(QFileInfo(to).absolutePath()) || !QFile::rename(from, to))
    error(QStringLiteral("計算結果を移動できません。"), to);
}
}

void publishResultFiles(const QString &work, const QString &destination, bool dos) {
  const QDir target(destination);
  const QString inventoryName = target.filePath(".openmx-outputs.json");
  QJsonObject inventory;
  if (QFileInfo::exists(inventoryName)) {
    inventory = readObject(inventoryName);
    if (inventory.value("format").toInt() != 1)
      error(QStringLiteral("計算結果の管理ファイルを読み取れません。"), inventoryName);
  } else {
    inventory = oldDesktopInventory(target);
  }
  QSet<QString> previous;
  for (const auto &key : dos ? QStringList{"dos"} : QStringList{"engine","dos"})
    for (const auto &entry : inventory.value(key).toArray()) {
      const auto name = entry.toString();
      checkPath(target, name);
      previous.insert(name);
    }

  QMap<QString,QString> incoming;
  for (const auto &file : filesBelow(work)) {
    if (!dos && file.startsWith(".openmx-console/")) continue;
    if (dos && (file == "results.Dos.val" || file == "results.Dos.vec")) continue;
    QString relative = file;
    if (dos) relative.prepend("dos/");
    else if (file == "input.dat" || file == "source.dat" || file.startsWith("data/"))
      relative.prepend("OpenMX-inputs/");
    checkPath(target, relative);
    const auto dest = target.filePath(relative);
    if (QFileInfo::exists(dest) && !previous.contains(relative))
      error(QStringLiteral("同名の既存ファイルがあります。保存先を変更できます。"), dest);
    incoming.insert(relative, QDir(work).filePath(file));
  }

  QTemporaryDir backup(target.filePath(".openmx-previous-XXXXXX"));
  if (!backup.isValid()) error(QStringLiteral("保存先に書き込めません。"), destination);
  QStringList saved, installed;
  try {
    for (const QString &name : previous) {
      const auto path = target.filePath(name);
      if (!QFileInfo::exists(path)) continue;
      if (!QFileInfo(path).isFile()) error(QStringLiteral("ファイルを置き換えられません。"), path);
      moveFile(path, backup.filePath(name));
      saved << name;
    }
    for (auto it = incoming.cbegin(); it != incoming.cend(); ++it) {
      moveFile(it.value(), target.filePath(it.key()));
      installed << it.key();
    }
    inventory.insert("format", 1);
    if (!dos) inventory.remove("dos");
    inventory.insert(dos ? "dos" : "engine", QJsonArray::fromStringList(installed));
    const auto bytes = QJsonDocument(inventory).toJson(QJsonDocument::Compact);
    QSaveFile next(inventoryName);
    if (!next.open(QIODevice::WriteOnly) || next.write(bytes) != bytes.size() || !next.commit())
      error(QStringLiteral("結果一覧を保存できません。"), inventoryName);
  } catch (...) {
    // Every successful rename is reversible until the inventory is committed.
    bool restored = true;
    for (const auto &name : installed)
      if (!QFile::rename(target.filePath(name), incoming.value(name))) restored = false;
    for (const auto &name : saved)
      if (!QFile::rename(backup.filePath(name), target.filePath(name))) restored = false;
    if (!restored) {
      backup.setAutoRemove(false);
      error(QStringLiteral("旧結果の復元先を確認してください。"), backup.path());
    }
    throw;
  }
  // Remove empty generated subdirectories only, deepest ones first.
  QStringList parents;
  for (const auto &name : previous) {
    auto parent = QFileInfo(name).path();
    while (parent != "." && !parents.contains(parent)) {
      parents << parent;
      parent = QFileInfo(parent).path();
    }
  }
  std::sort(parents.begin(), parents.end(), [](const QString &a, const QString &b){ return a.size() > b.size(); });
  for (const auto &path : parents) target.rmdir(path);
}
