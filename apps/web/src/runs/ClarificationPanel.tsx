import { useCallback, useEffect, useState } from "react";
import { Button } from "react-aria-components/Button";
import { useNavigate } from "react-router";
import { expectedContextOf, getBoundJson, sameContext, type BoundRequestOptions, type MeOut } from "../api/client";
import type { components } from "../api/schema";
import { CAPACITY_NOTICE, WriteStatus } from "../cases/common";
import { useSessionResource, useWriteEntries, useWriteLedger } from "../session/SessionProvider";
import { ErrorPanel, Status } from "../ui/feedback";
import { bad, digest, integer, record, uuid } from "./contracts";

type ClarificationView = components["schemas"]["ClarificationView"];
const ORDER = /^#W[0-9]{7}$/;

export async function getClarification(caseId: string, runId: string, options: BoundRequestOptions
): Promise<ClarificationView | null> {
  if (!uuid(caseId) || !uuid(runId)) bad();
  const response = await getBoundJson("/api/v1/cases/" + caseId + "/runs/" + runId + "/clarification", options);
  if (response === null) return null;
  const value = record(response);
  const ids: unknown = value["candidate_order_ids"];
  if (value["case_id"] !== caseId || value["run_id"] !== runId || !integer(value["case_version"], 1)
      || !digest(value["candidates_sha256"]) || !Array.isArray(ids) || ids.length > 17
      || !ids.every((id: unknown) => typeof id === "string" && ORDER.test(id))
      || new Set(ids).size !== ids.length) bad();
  return value as ClarificationView;
}

export function ClarificationPanel({ caseId, runId, me }: { caseId: string; runId: string; me: MeOut }) {
  const load = useCallback((options: BoundRequestOptions) => getClarification(caseId, runId, options), [caseId, runId]);
  const { resource, reload } = useSessionResource(load, "clarification:" + runId);
  const ledger = useWriteLedger();
  const entries = useWriteEntries();
  const navigate = useNavigate();
  const [order, setOrder] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const entry = entries.find((e) => e.kind === "clarificationReply" && e.caseId === caseId && e.runId === runId
    && sameContext(e.context, expectedContextOf(me)));
  const applied = entry?.result?.kind === "clarificationReply" ? entry.result.value.run_id : null;
  useEffect(() => {
    if (applied !== null && entry !== undefined) {
      ledger.consume(entry.id);
      void navigate("/cases/" + caseId + "/runs/" + applied);
    }
  }, [applied, caseId, entry, ledger, navigate]);
  const view = resource.status === "ready" ? resource.data : null;
  const blocked = entry?.phase === "inFlight" || entry?.phase === "unknown" || applied !== null;
  const submit = (): void => {
    if (view === null || !view.candidate_order_ids.includes(order) || blocked) return;
    const result = ledger.begin({ kind: "clarificationReply", caseId, runId, ifMatch: view.case_version, payload: null,
      clarification: { candidates_sha256: view.candidates_sha256, reply: order } });
    setNotice("refused" in result && result.refused === "capacity" ? CAPACITY_NOTICE : null);
  };
  return <section className="proposal-panel" aria-label="Order clarification">
    <h3>Order clarification</h3>
    {resource.status === "loading" ? <Status label="Loading candidate orders" /> : null}
    {resource.status === "failed" ? <ErrorPanel error={resource.error} onRetry={reload} /> : null}
    {resource.status === "ready" && view === null ? <p>The clarification is no longer available.</p> : null}
    {view !== null && view.candidate_order_ids.length === 0 ? <p>No eligible orders are currently available.</p> : null}
    {view !== null && view.candidate_order_ids.length > 0 ? <form onSubmit={(event) => { event.preventDefault(); submit(); }}>
      <label>Order ID confirmed by the customer
        <select value={view.candidate_order_ids.includes(order) ? order : ""} disabled={blocked}
          onChange={(event) => { setOrder(event.currentTarget.value); }}>
          <option value="">Select an order</option>
          {view.candidate_order_ids.map((id) => <option key={id} value={id}>{id}</option>)}
        </select>
      </label>
      <Button type="submit" className="button" isDisabled={blocked || !view.candidate_order_ids.includes(order)}>
        Record reply and investigate
      </Button>
    </form> : null}
    {notice !== null ? <p role="alert">{notice}</p> : null}
    {entry !== undefined ? <WriteStatus entry={entry} onRefresh={reload} /> : null}
    <Button className="button" onPress={reload}>Refresh clarification</Button>
  </section>;
}
