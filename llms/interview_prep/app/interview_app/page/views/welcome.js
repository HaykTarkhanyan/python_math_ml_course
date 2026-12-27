// Before the door: what this is, the sign-in, and the class code.
import { busy, call, make, problemPlace } from "../dom.js";
import { state, t } from "../texts.js";

const GOOGLE = "M21.6 12.2c0-.7-.1-1.4-.2-2H12v3.9h5.4a4.6 4.6 0 0 1-2 3v2.5h3.2c1.9-1.7 3-4.3 3-7.4Z|#4285F4;M12 22c2.7 0 5-.9 6.6-2.4l-3.2-2.5c-.9.6-2 1-3.4 1-2.6 0-4.8-1.8-5.6-4.1H3.1v2.6A10 10 0 0 0 12 22Z|#34A853;M6.4 14a6 6 0 0 1 0-3.9V7.5H3.1a10 10 0 0 0 0 9L6.4 14Z|#FBBC05;M12 5.9c1.5 0 2.8.5 3.8 1.5l2.9-2.9A10 10 0 0 0 3.1 7.5l3.3 2.6C7.2 7.7 9.4 5.9 12 5.9Z|#EA4335";

export async function welcome(place, wrong) {
  const { login } = await call("GET", "/health");
  const example = [["example_1", "covered"], ["example_2", "covered"], ["example_3", "partly"], ["example_4", "missing"]];

  place.append(
    make("div", { class: "pitch" },
      make("h1", {}, t("welcome_title")),
      make("p", { class: "lead" }, t("welcome_lead")),
      make("a", { class: "button google", href: "/login" }, login === "google" && googleLogo(), t(login === "google" ? "sign_in_google" : "sign_in_demo")),
      make("p", { class: "problem", role: "alert" }, location.hash.endsWith("login_failed") ? t("login_failed") : ""),
      make("p", { class: "soft small" }, login === "google" && `${t("sign_in_note")} `, make("a", { href: "/privacy" }, t("saved_title")))),

    // the whole idea in one picture: a question, an answer, and the points that were in it
    make("figure", { class: "example" },
      make("p", { class: "asked" }, t("example_question")),
      make("p", { class: "said" }, t("example_answer")),
      make("ul", { class: "points" }, example.map(([name, verdict]) =>
        make("li", { class: verdict }, make("i", { class: verdict }), make("span", {}, t(name)), make("small", {}, t(verdict)))))),
  );
}

export async function code(place) {
  const field = make("input", { id: "code", required: true, maxlength: 100, autocomplete: "off", value: sessionStorage.code ?? "" });
  const button = make("button", {}, t("code_send"));
  const form = make("form", {
    class: "narrow",
    onsubmit(event) {
      event.preventDefault();
      busy(button, async () => {
        await call("POST", "/me/code", { code: field.value });
        sessionStorage.removeItem("code");
        dispatchEvent(new Event("reload_me"));
      });
    },
  },
    make("h1", {}, t("code_title", { name: state.me.name })),
    make("p", {}, t("code_lead")),
    make("label", { for: "code" }, t("code")), field, button, problemPlace());
  place.append(form);
  field.focus();
  if (field.value) form.requestSubmit();                         // came with the link from the group chat: nothing to type
}

function googleLogo() {
  const space = "http://www.w3.org/2000/svg";
  const logo = document.createElementNS(space, "svg");
  logo.setAttribute("viewBox", "0 0 24 24");
  for (const part of GOOGLE.split(";")) {
    const [d, fill] = part.split("|");
    const path = document.createElementNS(space, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", fill);
    logo.append(path);
  }
  return logo;
}
