/**
 * QuantOS Weekly: sign-ups, unsubscribes and the weekly issue, run as a Google Apps Script web app.
 *
 * Lives in the dedicated QuantOS Gmail account, bound to the "QuantOS Weekly subscribers" Google Sheet.
 * Setup (once): paste this file into Extensions → Apps Script, run setup(), then Deploy → Web app (Anyone).
 *
 *   POST {email, website, source}        a visitor signs up from the site (website = hidden honeypot field)
 *   GET  ?a=unsub&t=<token>              the unsubscribe link in every email
 *   POST {action:"issue", key}           GitHub Actions: this week's subject + HTML + active subscribers
 *   POST {action:"sent",  key, hash}     GitHub Actions: issue went out → archive the Doc and clear it
 *
 * The key is a random secret made by setup(); only GitHub Actions knows it (repo secret NEWSLETTER_TOKEN).
 */

var SITE = "https://dhruvilgalaiya.github.io/QuantOS/";
var HEADER = ["email", "status", "token", "created_at", "source"];
var EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

// ------------------------------------------------------------------ setup (run once by hand)

function setup() {
  var props = PropertiesService.getScriptProperties();
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sheet = ss.getSheetByName("Subscribers") || ss.insertSheet("Subscribers");
  if (sheet.getLastRow() === 0) sheet.appendRow(HEADER);
  sheet.setFrozenRows(1);

  if (!props.getProperty("DOC_ID")) {
    var doc = DocumentApp.create("QuantOS Weekly – next issue");
    doc.getBody().setText("Subject line goes here\n\nWrite this week's headlines and notes below. The numbers table is added automatically.");
    props.setProperty("DOC_ID", doc.getId());
  }
  if (!props.getProperty("ARCHIVE_ID")) {
    props.setProperty("ARCHIVE_ID", DriveApp.createFolder("QuantOS Weekly – sent issues").getId());
  }
  if (!props.getProperty("KEY")) props.setProperty("KEY", Utilities.getUuid() + Utilities.getUuid().replace(/-/g, ""));
  props.setProperty("SHEET_ID", ss.getId());

  Logger.log("Issue Doc:  https://docs.google.com/document/d/" + props.getProperty("DOC_ID") + "/edit");
  Logger.log("GitHub secret NEWSLETTER_TOKEN = " + props.getProperty("KEY"));
}

// ------------------------------------------------------------------ web app entry points

function doPost(e) {
  var body = {};
  try {
    body = JSON.parse((e && e.postData && e.postData.contents) || "{}");
  } catch (err) {
    return json_({ ok: false, error: "bad_request" });
  }
  if (body.action === "issue" || body.action === "sent") {
    if (!body.key || body.key !== prop_("KEY")) return json_({ ok: false, error: "forbidden" });
    return body.action === "issue" ? json_(issue_()) : json_(markSent_(body.hash));
  }
  return json_(subscribe_(body));
}

function doGet(e) {
  var p = (e && e.parameter) || {};
  if (p.a === "unsub" && p.t) return page_(unsubscribe_(p.t));
  return page_("This address is only used by the QuantOS weekly email.");
}

// ------------------------------------------------------------------ subscribers

function sheet_() {
  return SpreadsheetApp.openById(prop_("SHEET_ID")).getSheetByName("Subscribers");
}

function subscribe_(body) {
  if (body.website) return { ok: true }; // a bot filled the hidden field: pretend it worked, store nothing
  var email = String(body.email || "").trim().toLowerCase();
  if (email.length > 254 || !EMAIL_RE.test(email)) return { ok: false, error: "invalid_email" };
  var source = String(body.source || "site").slice(0, 40);

  var lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    var sh = sheet_();
    var rows = sh.getDataRange().getValues();
    for (var i = 1; i < rows.length; i++) {
      if (rows[i][0] === email) {
        if (rows[i][1] !== "active") sh.getRange(i + 1, 2).setValue("active"); // came back: switch on again
        return { ok: true };
      }
    }
    sh.appendRow([email, "active", Utilities.getUuid(), new Date(), source]);
    return { ok: true };
  } finally {
    lock.releaseLock();
  }
}

function unsubscribe_(token) {
  var sh = sheet_();
  var rows = sh.getDataRange().getValues();
  for (var i = 1; i < rows.length; i++) {
    if (rows[i][2] === token) {
      sh.getRange(i + 1, 2).setValue("unsubscribed");
      return "You're unsubscribed. You won't get the QuantOS weekly email again.";
    }
  }
  return "This unsubscribe link isn't recognised. You may already be unsubscribed.";
}

function active_() {
  var rows = sheet_().getDataRange().getValues();
  var out = [];
  for (var i = 1; i < rows.length; i++) if (rows[i][1] === "active") out.push({ email: rows[i][0], token: rows[i][2] });
  return out;
}

// ------------------------------------------------------------------ the weekly issue (Google Doc → HTML)

function issue_() {
  var body = DocumentApp.openById(prop_("DOC_ID")).getBody();
  var subject = "";
  var html = [];
  var list = null;
  for (var i = 0; i < body.getNumChildren(); i++) {
    var el = body.getChild(i);
    var type = el.getType();
    if (type !== DocumentApp.ElementType.PARAGRAPH && type !== DocumentApp.ElementType.LIST_ITEM) continue;
    var text = el.asText().getText();
    if (!subject) {
      if (text.trim()) subject = text.trim(); // first line with words = the email subject
      continue;
    }
    if (type === DocumentApp.ElementType.LIST_ITEM) {
      if (!list) { list = []; }
      list.push("<li>" + inline_(el.asText()) + "</li>");
      continue;
    }
    if (list) { html.push("<ul>" + list.join("") + "</ul>"); list = null; }
    if (!text.trim()) continue;
    var h = el.asParagraph().getHeading();
    var tag = h === DocumentApp.ParagraphHeading.HEADING1 || h === DocumentApp.ParagraphHeading.TITLE ? "h2"
      : h === DocumentApp.ParagraphHeading.HEADING2 || h === DocumentApp.ParagraphHeading.HEADING3 ? "h3" : "p";
    html.push("<" + tag + ">" + inline_(el.asText()) + "</" + tag + ">");
  }
  if (list) html.push("<ul>" + list.join("") + "</ul>");
  var out = html.join("\n");
  return {
    ok: true,
    subject: subject,
    html: out,
    hash: hash_(subject + "\n" + out),
    last_sent_hash: prop_("LAST_SENT_HASH") || "",
    subscribers: active_(),
  };
}

/** Bold, italic and links inside one paragraph, everything else escaped. */
function inline_(t) {
  var s = t.getText();
  var idx = t.getTextAttributeIndices();
  var out = "";
  for (var k = 0; k < idx.length; k++) {
    var start = idx[k];
    var end = k + 1 < idx.length ? idx[k + 1] : s.length;
    var part = esc_(s.substring(start, end));
    if (!part) continue;
    if (t.isBold(start)) part = "<strong>" + part + "</strong>";
    if (t.isItalic(start)) part = "<em>" + part + "</em>";
    var url = t.getLinkUrl(start);
    if (url && /^https?:\/\//.test(url)) part = '<a href="' + esc_(url) + '">' + part + "</a>";
    out += part;
  }
  return out;
}

function markSent_(hash) {
  var props = PropertiesService.getScriptProperties();
  var doc = DriveApp.getFileById(prop_("DOC_ID"));
  var stamp = Utilities.formatDate(new Date(), "Asia/Kolkata", "yyyy-MM-dd");
  doc.makeCopy("QuantOS Weekly " + stamp, DriveApp.getFolderById(prop_("ARCHIVE_ID")));
  DocumentApp.openById(prop_("DOC_ID")).getBody()
    .setText("Subject line goes here\n\nWrite next week's headlines and notes below. The numbers table is added automatically.");
  props.setProperty("LAST_SENT_HASH", String(hash || ""));
  return { ok: true };
}

// ------------------------------------------------------------------ helpers

function prop_(k) {
  return PropertiesService.getScriptProperties().getProperty(k);
}

function hash_(s) {
  return Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, s, Utilities.Charset.UTF_8)
    .map(function (b) { return ("0" + (b & 0xff).toString(16)).slice(-2); }).join("");
}

function esc_(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function json_(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}

function page_(msg) {
  return HtmlService.createHtmlOutput(
    '<div style="font:16px/1.6 -apple-system,Segoe UI,sans-serif;max-width:520px;margin:15vh auto;padding:0 24px;color:#152033">' +
      "<p>" + esc_(msg) + '</p><p><a href="' + SITE + '" style="color:#c97a0c">Back to QuantOS</a></p></div>'
  ).setTitle("QuantOS weekly email");
}
