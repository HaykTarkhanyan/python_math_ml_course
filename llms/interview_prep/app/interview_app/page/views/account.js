// The account: what is left of the money, what we keep, and the way out.
import { busy, call, make, problemPlace } from "../dom.js";
import { TELEGRAM, dollars, state, t } from "../texts.js";

export async function account(place) {
  const me = state.me = await call("GET", "/me");
  const reload = () => dispatchEvent(new Event("reload_me"));
  const remove = make("button", { type: "button", class: "plain" }, t("delete_account"));
  remove.addEventListener("click", () => {
    if (remove.dataset.sure) return busy(remove, async () => { await call("DELETE", "/me"); localStorage.removeItem("choice"); reload(); });
    remove.dataset.sure = "yes";
    remove.textContent = t("really_delete_account");
  });

  place.append(
    make("h1", {}, me.name),
    make("h2", {}, t("money_title")),
    make("div", { class: "bars" }, make("div", {},
      make("span", { class: "bar" }, make("span", { style: `width: ${100 * me.left / me.allowance}%` })),
      make("span", { class: "amount" }, t("money_left", { left: dollars(me.left), allowance: me.allowance })))),
    make("p", { class: "soft" }, t("money_note", { allowance: me.allowance }), " ", make("a", { href: TELEGRAM, target: "_blank", rel: "noopener" }, t("write_to_owner"))),
    make("h2", {}, t("saved_title")), make("p", {}, t("saved_note"), " ", make("a", { href: "/privacy" }, t("more"))),
    make("div", { class: "row" },
      make("button", { type: "button", class: "quiet", onclick: ({ target }) => busy(target, async () => { await call("POST", "/logout"); reload(); }) }, t("sign_out")),
      remove),
    problemPlace());
}
