import { createHash } from "node:crypto";
import { MCP_APP_MAX_COLLECTION_ENTRIES, MCP_APP_MAX_ID_BYTES, MCP_APP_MAX_IN_FLIGHT_REQUESTS, MCP_APP_MAX_METHOD_BYTES,
  MCP_APP_MAX_REQUEST_BYTES, MCP_APP_MAX_REQUEST_DEPTH, MCP_APP_MAX_REQUEST_NODES, MCP_APP_REQUEST_BURST,
  MCP_APP_REQUESTS_PER_SECOND, MCP_APP_SCHEME, type McpAppCsp } from "../shared/mcpApps";

export const MCP_APP_SCHEME_PRIVILEGES = { standard: true, secure: true, supportFetchAPI: false, corsEnabled: false };
const escape = (value: string): string => JSON.stringify(value).replace(/</g, "\\u003c").replace(/>/g, "\\u003e");

/** Trusted, capability-free relay. The inner app never sees a Studio preload. */
export function mcpAppProxyDocument(viewId: string, token: string): { html: string; csp: string } {
  const resourceUrl = `${MCP_APP_SCHEME}://${viewId}/resource.html`;
  const script = `"use strict";const token=${escape(token)},resourceUrl=${escape(resourceUrl)},maxBytes=${MCP_APP_MAX_REQUEST_BYTES},maxDepth=${MCP_APP_MAX_REQUEST_DEPTH},maxNodes=${MCP_APP_MAX_REQUEST_NODES},maxEntries=${MCP_APP_MAX_COLLECTION_ENTRIES},maxIdBytes=${MCP_APP_MAX_ID_BYTES},maxMethodBytes=${MCP_APP_MAX_METHOD_BYTES},maxPending=${MCP_APP_MAX_IN_FLIGHT_REQUESTS},burst=${MCP_APP_REQUEST_BURST},perSecond=${MCP_APP_REQUESTS_PER_SECOND};let app,hostOrigin,loaded=false,requestTokens=burst,tokenTime=performance.now();const pending=new Set;
const send=message=>parent.postMessage({omniMcpApp:token,message},hostOrigin||"*");
const key=id=>typeof id+":"+id;
const reject=(message,code,text)=>{const id=typeof message?.id==="string"?message.id.length<=maxIdBytes&&new TextEncoder().encode(message.id).byteLength<=maxIdBytes?message.id:null:typeof message?.id==="number"?Number.isSafeInteger(message.id)?message.id:null:undefined;if(id!==undefined)app?.contentWindow?.postMessage({jsonrpc:"2.0",id,error:{code,message:text}},"*")};
const stringBytes=value=>{let bytes=2;for(let index=0;index<value.length;index++){const code=value.charCodeAt(index);if(code===34||code===92)bytes+=2;else if(code<=31)bytes+=[8,9,10,12,13].includes(code)?2:6;else if(code<=127)bytes+=1;else if(code<=2047)bytes+=2;else if(code>=55296&&code<=56319&&index+1<value.length&&value.charCodeAt(index+1)>=56320&&value.charCodeAt(index+1)<=57343){bytes+=4;index++}else if(code>=55296&&code<=57343)bytes+=6;else bytes+=3;if(bytes>maxBytes)return bytes}return bytes};
const bounded=value=>{let nodes=0,forecast=0,json;const reserve=bytes=>(forecast+=bytes)<=maxBytes,ancestors=new Set,stack=[{value,depth:0}];while(stack.length){const frame=stack.pop();if(frame.leave){ancestors.delete(frame.leave);continue}if(++nodes>maxNodes||frame.depth>maxDepth)return false;const item=frame.value;if(item===null){if(!reserve(4))return false;continue}if(typeof item==="boolean"){if(!reserve(item?4:5))return false;continue}if(typeof item==="number"){if(!Number.isFinite(item)||!reserve(String(item).length))return false;continue}if(typeof item==="string"){if(!reserve(stringBytes(item)))return false;continue}if(!item||typeof item!=="object")return false;if(!Array.isArray(item)&&Object.getPrototypeOf(item)!==Object.prototype&&Object.getPrototypeOf(item)!==null||ancestors.has(item))return false;const array=Array.isArray(item),keys=[];if(array&&item.length>maxEntries)return false;for(const name in item)if(Object.prototype.hasOwnProperty.call(item,name)&&keys.push(name)>maxEntries)return false;if(array){if(keys.length!==item.length||keys.some((name,index)=>name!==String(index))||!reserve(2+Math.max(0,item.length-1)))return false}else{if(!reserve(2+Math.max(0,keys.length-1)))return false;for(const name of keys)if(!reserve(stringBytes(name)+1))return false}ancestors.add(item);stack.push({value:null,depth:frame.depth,leave:item});for(let index=keys.length-1;index>=0;index--){const field=Object.getOwnPropertyDescriptor(item,keys[index]);if(!field||!("value" in field))return false;stack.push({value:field.value,depth:frame.depth+1})}}try{json=JSON.stringify(value)}catch{return false}return typeof json==="string"&&forecast<=maxBytes&&json.length<=maxBytes&&new TextEncoder().encode(json).byteLength<=maxBytes};
addEventListener("message",event=>{const data=event.data;
 if(event.source===parent){if(!data||data.omniMcpApp!==token||!data.message)return;
  if(hostOrigin!==undefined&&event.origin!==hostOrigin)return;hostOrigin=event.origin;
  const message=data.message;if(message.jsonrpc!=="2.0")return;
  if(message.method==="ui/notifications/sandbox-proxy-ping"){if(!loaded)send({jsonrpc:"2.0",method:"ui/notifications/sandbox-proxy-ready"});return;}
  if(message.method==="ui/notifications/sandbox-resource-ready"){
   if(loaded||message.params?.resourceUrl!==resourceUrl||typeof message.params?.html!=="string")return;
   loaded=true;app=document.createElement("iframe");app.title="Connected app";app.sandbox="allow-scripts";
   app.referrerPolicy="no-referrer";app.allow="camera 'none'; microphone 'none'; geolocation 'none'; clipboard-write 'none'";
   app.src=resourceUrl;document.body.appendChild(app);return;
  }
  if(message.method?.startsWith("ui/notifications/sandbox-"))return;
  if((typeof message.id==="string"||typeof message.id==="number")&&!message.method)pending.delete(key(message.id));
  app?.contentWindow?.postMessage(message,"*");return;
 }
 if(!app||event.source!==app.contentWindow||event.origin!=="null"||!data||data.jsonrpc!=="2.0")return;
 if(typeof data.method==="string"&&data.method.startsWith("ui/notifications/sandbox-"))return;
 const now=performance.now();requestTokens=Math.min(burst,requestTokens+(now-tokenTime)*perSecond/1000);tokenTime=now;
 if(requestTokens<1){reject(data,-32000,"App request rate limit exceeded.");return}requestTokens-=1;
 if(typeof data.method!=="string"||data.method.length>maxMethodBytes||new TextEncoder().encode(data.method).byteLength>maxMethodBytes||typeof data.id==="string"&&(data.id.length>maxIdBytes||new TextEncoder().encode(data.id).byteLength>maxIdBytes)){reject(data,-32600,"Invalid app request.");return}
 if(!bounded(data)){reject(data,-32600,"App request exceeds the message limit.");return}
 const hasId=typeof data.id==="string"||typeof data.id==="number",requestKey=hasId?key(data.id):"";
 if(hasId&&!pending.has(requestKey)&&pending.size>=maxPending){reject(data,-32000,"Too many App requests are in progress.");return}
 if(hasId)pending.add(requestKey);
 send(data);
});send({jsonrpc:"2.0",method:"ui/notifications/sandbox-proxy-ready"});`;
  const hash = createHash("sha256").update(script).digest("base64");
  return { html: `<!doctype html><html><head><meta charset="utf-8"><title>Connected app sandbox</title><style>html,body,iframe{margin:0;width:100%;height:100%;border:0;display:block}body{overflow:hidden}</style></head><body><script>${script}</script></body></html>`,
    csp: `default-src 'none'; script-src 'sha256-${hash}'; style-src 'unsafe-inline'; frame-src ${MCP_APP_SCHEME}://${viewId}; object-src 'none'; base-uri 'none'; form-action 'none'` };
}
export function mcpAppResourceCsp(csp: McpAppCsp): string {
  const origins = (values: string[]): string => values.length ? values.join(" ") : "'none'";
  return [`default-src 'none'`, `script-src 'unsafe-inline' ${csp.resourceDomains.join(" ")}`,
    `style-src 'unsafe-inline' ${csp.resourceDomains.join(" ")}`, `img-src data: blob: ${csp.resourceDomains.join(" ")}`,
    `media-src data: blob: ${csp.resourceDomains.join(" ")}`, `font-src data: ${csp.resourceDomains.join(" ")}`,
    `connect-src ${origins(csp.connectDomains)}`, `frame-src ${origins(csp.frameDomains)}`, `base-uri ${origins(csp.baseUriDomains)}`,
    `object-src 'none'`, `form-action 'none'`, `sandbox allow-scripts`].join("; ");
}

export interface McpAppFrame { url: string; parent?: McpAppFrame | null; }
/** Includes descendants even when the sandboxed child's browser origin is opaque. */
export function mcpAppFrameOwner(frame?: McpAppFrame | null): string | undefined {
  const visited = new Set<McpAppFrame>();
  while (frame && !visited.has(frame)) {
    const current = frame; visited.add(current);
    try { const url = new URL(current.url); if (url.protocol === `${MCP_APP_SCHEME}:`) return url.hostname; frame = current.parent; }
    catch { try { frame = current.parent; } catch { return undefined; } }
  }
  return undefined;
}

export function mcpAppRequestHeaders(headers: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(headers).filter(([key]) => !["cookie", "authorization", "proxy-authorization", "referer"].includes(key.toLowerCase())));
}
export function mcpAppResponseHeaders(headers: Record<string, string[]>): Record<string, string[]> {
  return Object.fromEntries(Object.entries(headers).filter(([key]) => !["set-cookie", "set-cookie2", "clear-site-data"].includes(key.toLowerCase())));
}

/** Subframes have no authority to navigate themselves or the trusted relay. */
export function allowMcpAppFrameNavigation(input: { url: string; frame?: McpAppFrame | null; initiator?: McpAppFrame | null; isMainFrame: boolean }, allowNested?: (owner: string, url: string) => boolean): boolean {
  if (input.isMainFrame) return false;
  const initiator = mcpAppFrameOwner(input.initiator), current = mcpAppFrameOwner(input.frame);
  let target: URL; try { target = new URL(input.url); } catch { return false; }
  if (initiator || current) {
    // Only the trusted proxy may perform the one inner resource load. Its
    // opaque descendant cannot navigate itself back to that privileged proxy.
    if (initiator && input.initiator?.url === `${MCP_APP_SCHEME}://${initiator}/proxy.html` &&
      target.href === `${MCP_APP_SCHEME}://${initiator}/resource.html` && (!current || current === initiator)) return true;
    const owner = current ?? initiator!;
    return Boolean(input.frame?.parent && input.frame.parent.url !== `${MCP_APP_SCHEME}://${owner}/proxy.html` &&
      target.protocol !== `${MCP_APP_SCHEME}:` && allowNested?.(owner, target.href));
  }
  return target.protocol === `${MCP_APP_SCHEME}:` && target.pathname === "/proxy.html";
}
